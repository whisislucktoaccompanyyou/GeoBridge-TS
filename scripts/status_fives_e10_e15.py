#!/usr/bin/env python3
"""Show E10--E15 branch progress without attaching to a training process."""
import argparse
import json
import os
from pathlib import Path
import time


def read(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def inspect(root):
    server = read(root/'server_status.json')
    plan = read(root/'plan.json')
    jobs = plan.get('jobs', [])
    states = {j['id']: read(root/'jobs'/j['id']/'status.json') for j in jobs}
    done = sum(s.get('state') == 'completed' for s in states.values())
    failed = [j['id'] for j in jobs if states[j['id']].get('state') in ('failed','blocked','interrupted')]
    lines = [f'结果目录: {root}', f'总状态: {server.get("state", "preparing")}',
             f'任务: {done}/{len(jobs)} 完成，失败/受阻 {len(failed)}']
    for job in jobs:
        state = states[job['id']]
        progress = read(root/'jobs'/job['id']/'progress.json')
        if state.get('state') == 'running' or progress:
            lines.append(f'{job["id"]:<16} {state.get("state", "queued"):<10} '
                         f'{progress.get("step", 0)}/{progress.get("total", job.get("steps", 0))} '
                         f'GPU={state.get("gpu", "-")}')
    if failed:
        lines.append('失败任务日志: ' + ', '.join(f'jobs/{j}/error.txt' for j in failed))
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run_dir', type=Path)
    p.add_argument('--watch', type=float)
    args = p.parse_args()
    while True:
        if args.watch:
            print('\033[2J\033[H', end='')
        print(inspect(args.run_dir.resolve()), flush=True)
        if not args.watch:
            return
        time.sleep(args.watch)


if __name__ == '__main__':
    main()
