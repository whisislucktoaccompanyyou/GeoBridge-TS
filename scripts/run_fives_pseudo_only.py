"""Linux E9 entry. All relative paths resolve against GeoBridge-TS."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def show(root):
    file = root/'status.json'
    if not file.exists():
        print(f'尚无状态记录 {file}')
        return
    status = json.loads(file.read_text(encoding='utf-8'))
    if status['state'] == 'training':
        path = Path(status['detail'])
        if path.exists():
            row = json.loads(path.read_text(encoding='utf-8'))
            n = row['step']-row['initial_step']
            if n > 0:
                row['eta_seconds'] = round((row['total']-row['step'])*row['elapsed']/n)
            status.update(row)
    status['seconds_since_update'] = round(time.time()-status.get('updated_at', status['updated']))
    if status.get('eta_seconds') is not None:
        finish = datetime.now(timezone(timedelta(hours=8))) + timedelta(seconds=status['eta_seconds'])
        status['estimated_finish_beijing'] = finish.isoformat(timespec='seconds')
    if status['state'] not in ('completed', 'failed') and sys.platform.startswith('linux'):
        status['pid_present'] = Path('/proc', str(status['pid'])).exists()
    print(json.dumps(status, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=PROJECT/'config/fives_pseudo_only.json')
    p.add_argument('--history-dir', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--seed', type=int)
    p.add_argument('--device')
    p.add_argument('--status', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--end-only', action='store_true')
    args = p.parse_args()
    options = json.loads(args.config.read_text(encoding='utf-8-sig'))
    history = (PROJECT/(args.history_dir or options['history_dir'])).resolve()
    root = (PROJECT/(args.output_dir or options['output_dir'])).resolve()
    if args.status:
        return show(root)
    if root.is_relative_to(history) or history.is_relative_to(root):
        p.error('请使用独立的 E9 输出目录')
    if not (history/'data/prepared.json').is_file():
        p.error(f'未找到原运行数据，请用 --history-dir 指向 E6/E8 运行目录 {history}')
    if (root/'data/prepared.json').exists() or (root/'plan.json').exists():
        p.error('输出目录已有其他实验')
    from pseudo_labels.jobs import RunLock
    with RunLock(root/'.e9.lock'):
        if (root/'run.json').exists() and not args.resume:
            p.error('已有 E9 结果，请加 --resume 或选择新目录')
        import torch
        from training.fives_pseudo_only import progress, run
        torch.set_num_threads(2)
        device = args.device or options['device']
        seed = options['seed'] if args.seed is None else args.seed
        try:
            if device.startswith('cuda'):
                torch.cuda.set_device(torch.device(device if ':' in device else 'cuda:0'))
            run(root, history, seed, device, options['include_three_epochs'] and not args.end_only)
        except BaseException:
            progress(root, 'failed', error=traceback.format_exc())
            raise
        print(root/'实验九结果汇总.xlsx')


if __name__ == '__main__':
    main()
