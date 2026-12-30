#!/usr/bin/env python3
from __future__ import annotations
import argparse
from datetime import datetime
import json
from pathlib import Path
import time

def read(path):
    try: return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError): return {}

def show(root):
    root=Path(root).resolve(); plan=read(root/'plan.json'); jobs=plan.get('jobs',[])
    states={j['id']:read(root/'jobs'/j['id']/ 'status.json') for j in jobs}
    done=sum(s.get('state')=='completed' for s in states.values()); failed=[j['id'] for j in jobs if states[j['id']].get('state') in ('failed','interrupted')]
    running=[j for j in jobs if states[j['id']].get('state')=='running']
    rem=sum(j.get('estimate_seconds',700) for j in jobs if states[j['id']].get('state')!='completed')
    eta=datetime.fromtimestamp(time.time()+rem/max(1,len(running) or len(plan.get('gpus',[])) or 1)).strftime('%Y-%m-%d %H:%M:%S')
    out=[f'结果目录: {root}',f'总状态: {read(root/"server_status.json").get("state","preparing")}',f'任务: {done}/{len(jobs)} 完成，失败/中断 {len(failed)}',f'预计完成: {eta}（约剩 {rem/max(1,len(running) or len(plan.get("gpus",[])) or 1)/3600:.1f} 小时）']
    for j in running:
        p=read(root/'jobs'/j['id']/ 'progress.json'); s=states[j['id']]
        out.append(f"{j['id']:<26} {p.get('step',0)}/{p.get('total',j.get('steps',0))} GPU={s.get('gpu','-')} {p.get('stage','')}")
    if failed: out.append('失败任务日志: '+', '.join(f'jobs/{x}/error.txt' for x in failed))
    return '\n'.join(out)

def main():
    p=argparse.ArgumentParser();p.add_argument('run_dir',type=Path);p.add_argument('--watch',type=float);a=p.parse_args()
    while True:
        if a.watch: print('\033[2J\033[H',end='')
        print(show(a.run_dir),flush=True)
        if not a.watch:return
        time.sleep(a.watch)
if __name__=='__main__':main()
