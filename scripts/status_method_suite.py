#!/usr/bin/env python3
"""Read small JSON telemetry files; no torch or GPU access required."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import time
from datetime import datetime
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parents[1]
TZ = ZoneInfo('Asia/Shanghai')


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (TypeError, ProcessLookupError, PermissionError):
        return False


def duration(seconds):
    seconds = max(0, int(seconds))
    return f'{seconds//3600}小时{seconds%3600//60:02d}分'


def inspect(root):
    now = time.time()
    plan = read(root / 'suite_status.json')
    server = read(root / 'server_status.json')
    if not plan:
        return f'尚无训练记录：{root}\n启动器：{server.get("state", "未启动")}；见 server.log'
    rows, samples, overheads = [], {}, []
    train = plan['config']['training']
    for queue in plan['queues']:
        for method, direction, seed in queue['tasks']:
            folder = root / method / direction / f'seed_{seed}'
            state = read(folder / 'task_status.json')
            phases = {p.stem.removeprefix('progress_'): read(p)
                      for p in folder.glob('progress_*.json')}
            done = state.get('state') == 'completed' and bool(read(folder / 'test/summary.json'))
            status = state.get('state', 'queued')
            if done:
                status = 'completed'
            elif status == 'running' and not alive(state.get('pid')):
                status = 'interrupted'
            for phase, p in phases.items():
                steps = p.get('step', 0)-p.get('initial_step', 0)
                if steps > 0:
                    samples.setdefault((method, phase), []).append(p['elapsed']/steps)
            if done and state.get('elapsed', 0) > 5:
                elapsed = sum(p.get('elapsed', 0) for p in phases.values())
                overheads.append(max(0, state['elapsed']-elapsed))
            expected = {'supervised': train['epochs']*train['steps_per_epoch']}
            # Pool size is determined only after the audit; never infer it from 8k.
            pools = plan.get('pool_sizes', {})
            if method == 'pseudo_pretrain' and not plan['config']['model']['e1_weights']:
                expected = {'pseudo': pools.get('xp', 0)*train['pseudo_pretrain_epochs'], **expected}
            if method == 'ssl_pretrain':
                expected = {'denoise': pools.get('x', 0)*train['self_supervised_epochs'], **expected}
            rows.append(dict(method=method, direction=direction, seed=seed, folder=folder,
                             device=queue['device'], status=status, phases=phases, expected=expected,
                             state=state))
    queue_remaining = {q['device']: 0. for q in plan['queues']}
    uncertain, missing = False, False
    details = []
    completed = sum(r['status'] == 'completed' for r in rows)
    failed = sum(r['status'] in ('failed', 'interrupted') for r in rows)
    done_steps, total_steps = 0, 0
    labels = dict(completed='完成', failed='失败', running='运行', queued='排队', interrupted='中断')
    for r in rows:
        expected, phases, status = r['expected'], r['phases'], r['status']
        total = sum(expected.values())
        steps = total if status == 'completed' else sum(min(phases.get(k, {}).get('step', 0), v)
                                                       for k, v in expected.items())
        done_steps += steps
        total_steps += total
        eta, rough = 0., False
        if status in ('queued', 'running'):
            for phase, count in expected.items():
                left = count-phases.get(phase, {}).get('step', 0)
                if left <= 0:
                    continue
                rates = samples.get((r['method'], phase), [])
                if not rates:
                    rates = [v for (m, p), values in samples.items() for v in values
                             if p == phase or phase != 'supervised']
                    rough = True
                if rates:
                    eta += left * statistics.median(rates)
                else:
                    missing = True
            # Evaluation and setup also consume time; learn this overhead from completed tasks.
            eta += statistics.median(overheads) if overheads else 30
            rough = rough or not overheads
            queue_remaining[r['device']] += eta
            uncertain = uncertain or rough
        current = max(phases.values(), key=lambda p: p.get('updated_at', 0), default={})
        phase_text = f"{current.get('phase', '初始化')} {current.get('step', 0)}/{current.get('total', 0)}" if current else '—'
        age = now-current.get('updated_at', now)
        stale = f'，{int(age)}秒未更新' if status == 'running' and age > 90 else ''
        task_eta = ('，剩余约'+duration(eta)+('（粗估）' if rough else '')) if status == 'running' and not missing else ''
        details.append(f"{r['device']:7s} {labels.get(status, status):4s} {r['method']:18s} "
                       f"{r['direction']:15s} s{r['seed']} {phase_text}{task_eta}{stale}")
    state = plan['state']
    if state in ('preparing', 'running') and not alive(plan.get('pid')):
        state = 'interrupted'
    text = [f'北京时间：{datetime.fromtimestamp(now, TZ):%Y-%m-%d %H:%M:%S}',
            f'目录：{root}', f'状态：{state}；模拟数据：{plan["mock"]}',
            f'任务：{completed}/{len(rows)} 完成，{failed} 失败/中断；训练步数 {done_steps}/{total_steps} '
            f'({done_steps/max(1,total_steps):.1%})']
    if state == 'preparing':
        text.append('正在审计数据/建立风格库；训练开始采样速度后显示 ETA。')
        prep = read(root / 'data/style_progress.json') or read(root / 'data/kaggle/progress.json')
        if prep:
            step, total = prep['step'], prep['total']
            remaining = prep['elapsed']/max(1, step)*(total-step)
            text.append(f'当前 {prep["stage"]}：{step}/{total}；本阶段预计结束 '
                        f'{datetime.fromtimestamp(prep["updated_at"]+remaining, TZ):%Y-%m-%d %H:%M:%S}。')
    elif state == 'running' and not missing:
        seconds = max(queue_remaining.values(), default=0)
        text.append(f'预计队列结束：{datetime.fromtimestamp(now+seconds, TZ):%Y-%m-%d %H:%M:%S} '
                    f'（剩余约 {duration(seconds)}；{"粗估" if uncertain else "实测外推"}）')
        text.extend(f'{d} 队列剩余约 {duration(s)}' for d, s in queue_remaining.items())
    elif state == 'running':
        text.append('预计结束：等待足够的训练速度样本。')
    if failed or state in ('failed', 'interrupted'):
        text.append('存在未完成项；修复后用同一启动命令追加 --resume。失败原因见各任务 error.txt / server.log。')
    text.extend(['ETA 会随方法实测速率更新，包含验证/测试开销估计，不含失败重跑耗时。', *details,
                 f'结果：{root / "method_suite_results.xlsx"}', f'汇总：{root / "dataset_summary.csv"}'])
    return '\n'.join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', nargs='?', type=Path,
                        default=Path(os.getenv('GEOBRIDGE_RUN_DIR', PROJECT / 'runs/method_suite_20261216')))
    parser.add_argument('--watch', type=float, metavar='SECONDS', help='持续刷新，例如 --watch 30')
    args = parser.parse_args()
    if args.watch is not None and args.watch < 1:
        parser.error('--watch 必须至少为 1 秒')
    try:
        while True:
            if args.watch:
                print('\033[2J\033[H', end='')
            print(inspect(args.run_dir.resolve()), flush=True)
            if not args.watch:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
