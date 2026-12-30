#!/usr/bin/env python3
"""Aggregate E11, E13 and E15 progress with rough remaining-time estimates."""
from __future__ import annotations
import argparse, json, re, subprocess, time
from pathlib import Path


def read(path):
    try: return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError): return {}


def runner(root):
    server=read(root/'server_status.json'); plan=read(root/'plan.json'); jobs=plan.get('jobs',[])
    states={j['id']:read(root/'jobs'/j['id']/'status.json') for j in jobs}
    done=sum(s.get('state')=='completed' for s in states.values())
    active=[]; eta=[]
    for j in jobs:
        p=read(root/'jobs'/j['id']/'progress.json'); s=states[j['id']]
        if s.get('state')=='running':
            step=p.get('step',0); total=p.get('total',j.get('steps',0)); active.append(f'{j["id"]} {step}/{total}')
            if step and p.get('elapsed',0): eta.append((total-step)/(step/p['elapsed']))
    suffix=', 运行中 ' + ', '.join(active) if active else ''
    prep=read(root/'prepare_progress.json')
    if not jobs and prep.get('step') and prep.get('elapsed'):
        remain=(prep['total']-prep['step'])/(prep['step']/prep['elapsed'])
        suffix += f'，数据准备预计剩余 {remain/60:.0f} 分钟'
    if eta: suffix += f'，当前任务预计 {max(eta)/60:.0f} 分钟'
    return f'{root.name}: {server.get("state","preparing")}, {done}/{len(jobs)} 完成' + suffix


def e15(root):
    log=root/'console.log'; text=''
    try: text=log.read_text(encoding='utf-8',errors='ignore')
    except OSError: pass
    matches=re.findall(r'E15-([ABC]) (\d+)/(\d+) loss=',text)
    if not matches: return f'{root.name}: 已启动，等待首个进度点'
    mode,step,total=matches[-1]; step=int(step); total=int(total)
    pid_file=root/'pid'; elapsed=max(1, time.time()-pid_file.stat().st_mtime) if pid_file.exists() else 1
    remain=(total-step)/(step/elapsed) if step else 0
    return f'{root.name}: {step}/{total} ({100*step/max(1,total):.1f}%)，预计剩余 {remain/60:.0f} 分钟'


def main():
    p=argparse.ArgumentParser(); p.add_argument('--watch',type=float); args=p.parse_args()
    project=Path(__file__).resolve().parents[1]; runs=project/'runs'
    while True:
        if args.watch: print('\033[2J\033[H',end='')
        print('E11/E13/E15 实验状态')
        for name in ('fives_e11_A_20261222_all_new','fives_e11_B_20261222_all_new','fives_e13_20261223_all_new'):
            print(runner(runs/name))
        for mode in 'ABC': print(e15(runs/f'fives_e15_{mode}_20261222'))
        try:
            print('GPU:', subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip().replace('\n',' | '))
        except Exception: pass
        if not args.watch: return
        time.sleep(args.watch)


if __name__=='__main__': main()
