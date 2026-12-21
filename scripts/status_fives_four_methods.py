#!/usr/bin/env python3
"""Read current study progress and estimate the finish of its task dependency graph."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import statistics
import time
from zoneinfo import ZoneInfo

PROJECT=Path(__file__).resolve().parents[1]
TZ=ZoneInfo('Asia/Shanghai')


def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}


def alive(pid):
    try:os.kill(pid,0);return True
    except (OSError,TypeError):return False


def duration(seconds):
    s=max(0,int(seconds));return f'{s//3600}小时{s%3600//60:02d}分'


def estimate(jobs,states,progress,n_gpus):
    """List scheduling includes prerequisites, active tasks and evaluation barriers."""
    rates={}
    for job in jobs:
        p=progress.get(job['id'],{});s=states[job['id']]
        steps=p.get('step',0)-p.get('initial_step',0)
        if steps>0 and p.get('elapsed',0)>0 and s['state'] not in ('failed','interrupted','blocked'):
            rates.setdefault(job['kind'],[]).append(p['elapsed']/steps)
    # Bootstrap estimates from the earlier A100 measurements; update with this run.
    # Cache loading changes performance, so unmeasured kinds stay explicitly coarse.
    defaults={'pretrain_pseudo':.10,'pretrain_structure':.12,'warmup':.12,
              'continuation':.12,'finetune':.12,'joint':.35,'evaluate':1.5}
    rough=any(j['kind'] not in rates for j in jobs if states[j['id']]['state'] not in ('completed','failed','blocked','interrupted'))
    def seconds(job):
        p=progress.get(job['id'],{})
        left=max(0,job['steps']-(p.get('step',0) if states[job['id']]['state']=='running' else 0))
        if job['kind'] in rates:rate=statistics.median(rates[job['kind']])
        elif job['kind'] in ('continuation','finetune') and 'warmup' in rates:rate=statistics.median(rates['warmup'])
        elif job['kind']=='joint' and 'warmup' in rates:rate=3*statistics.median(rates['warmup'])
        else:rate=defaults[job['kind']]
        return left*rate
    finish={j['id']:0. for j in jobs if states[j['id']]['state'] in ('completed','failed','blocked','interrupted')}
    slots=[0.]*max(1,n_gpus)
    for job in jobs:
        if states[job['id']]['state']=='running':
            i=min(range(len(slots)),key=lambda x:slots[x]);slots[i]=seconds(job);finish[job['id']]=slots[i]
    waiting=[j for j in jobs if states[j['id']]['state']=='queued']
    while waiting:
        ready=[j for j in waiting if all(d in finish for d in j['deps'])]
        if not ready:return None,rough
        # Account for every currently busy device when the next node becomes ready.
        job=min(ready,key=lambda j:max(min(slots),max((finish[d] for d in j['deps']),default=0)))
        i=min(range(len(slots)),key=lambda x:slots[x])
        start=max(slots[i],max((finish[d] for d in job['deps']),default=0))
        slots[i]=start+seconds(job);finish[job['id']]=slots[i];waiting.remove(job)
    return max(slots),rough


def inspect(root):
    now=time.time();server=read(root/'server_status.json');cfg=read(root/'config.json')
    lines=[f'北京时间 {datetime.fromtimestamp(now,TZ):%Y-%m-%d %H:%M:%S}',f'结果目录 {root}']
    if not server:
        p=read(root/'prepare_progress.json')
        lines.append('状态 数据准备中' if p and alive(p.get('pid')) else '状态 尚无运行中的启动器')
    else:
        state=server['state']
        if state in ('preparing','running') and not alive(server.get('pid')):state='interrupted'
        lines.append(f'状态 {state}，模拟数据 {server["mock"]}')
    plan=read(root/'plan.json');jobs=plan.get('jobs',[])
    if not jobs or server.get('state')=='preparing':
        p=read(root/'prepare_progress.json')
        if p:
            remaining=p['elapsed']/max(1,p['step'])*(p['total']-p['step'])
            lines.append(f'准备阶段 {p["stage"]}，{p["step"]}/{p["total"]}')
            lines.append(f'本准备阶段预计结束 {datetime.fromtimestamp(p["updated_at"]+remaining,TZ):%Y-%m-%d %H:%M:%S}')
        lines.append('准备完成后自动开始两卡训练，整体ETA在采到训练速度后更新。')
        return '\n'.join(lines)
    states={j['id']:read(root/'jobs'/j['id']/'status.json') or dict(state='queued') for j in jobs}
    progress={j['id']:read(root/'jobs'/j['id']/'progress.json') for j in jobs}
    final=lambda j:j['method'] in ('baseline','pseudo','teacher','structure') and not j.get('source',j['id']).startswith('pretrain_')
    train=[j for j in jobs if final(j) and j['kind']!='evaluate']
    evaluate=[j for j in jobs if final(j) and j['kind']=='evaluate']
    count=lambda group:sum(states[j['id']]['state']=='completed' for j in group)
    failed=[j for j in jobs if states[j['id']]['state'] in ('failed','blocked','interrupted')]
    lines.append(f'主实验训练 {count(train)}/{len(train)}，主实验最终测试 {count(evaluate)}/{len(evaluate)}，失败或受阻 {len(failed)}')
    shared=[j for j in jobs if j['kind']!='evaluate' and not final(j)]
    lines.append(f'共享预训练与人工预热 {count(shared)}/{len(shared)}')
    finished_steps=sum(j['steps'] if states[j['id']]['state']=='completed' else progress[j['id']].get('step',0) for j in jobs if j['kind']!='evaluate')
    total_steps=sum(j['steps'] for j in jobs if j['kind']!='evaluate')
    lines.append(f'训练更新 {finished_steps}/{total_steps}，{finished_steps/max(1,total_steps):.1%}')
    if server.get('state')=='running' and alive(server.get('pid')) and not failed:
        seconds,rough=estimate(jobs,states,progress,len(plan['gpus']))
        if seconds is not None:
            lines.append(f'预计全部结束 {datetime.fromtimestamp(now+seconds,TZ):%Y-%m-%d %H:%M:%S}，剩余约 {duration(seconds)}，'+('粗估' if rough else '按实测速度外推'))
        lines.append(f'预计时间包含共享预训练、{len(train)}组训练、阶段测试和三个数据集的最终测试，随实测更新。')
    names={'baseline':'实验一纯人工','pseudo':'实验二伪标签预训练','teacher':'实验三教师联合','structure':'实验四结构预训练'}
    for job in jobs:
        s=states[job['id']];p=progress[job['id']]
        if s['state']=='running':
            age=now-p.get('updated_at',s.get('started_at',now))
            extra=f'，{int(age)}秒未更新' if age>90 else ''
            lines.append(f'GPU {s.get("gpu")} {job["id"]}，{p.get("stage","初始化")}，{p.get("step",0)}/{job["steps"]}{extra}')
    lines+=['','人工标注数  实验一训练/测试  实验二训练/测试  实验三训练/测试  实验四训练/测试']
    labels={'queued':'待','running':'跑','completed':'完','failed':'失败','blocked':'受阻','interrupted':'中断'}
    for n in cfg.get('counts',[]):
        values=[]
        for m in names:
            values.append('/'.join(labels.get(states.get(prefix+f'{m}_{n}',{}).get('state','queued'),'?') for prefix in ('','evaluate_')))
        lines.append(f'{n:<10} '+ '             '.join(values))
    for job in failed:lines.append('失败或受阻 '+job['id']+'，详见 jobs/'+job['id']+'/error.txt 或 server.log')
    lines += ['',f'汇总表 {root/"fives_four_methods.xlsx"}',f'中文说明 {root/"README.md"}']
    if server.get('state')=='completed':lines.append(f'全部完成时间 {datetime.fromtimestamp(server["finished_at"],TZ):%Y-%m-%d %H:%M:%S}')
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir',nargs='?',type=Path,default=PROJECT/'runs/fives_four_methods_20261217')
    p.add_argument('--watch',type=float)
    args=p.parse_args()
    if args.watch is not None and args.watch<1:p.error('--watch 至少1秒')
    try:
        while True:
            if args.watch:print('\033[2J\033[H',end='')
            print(inspect(args.run_dir.resolve()),flush=True)
            if not args.watch:break
            time.sleep(args.watch)
    except KeyboardInterrupt:pass


if __name__=='__main__':main()
