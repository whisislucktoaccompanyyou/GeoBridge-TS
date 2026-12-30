#!/usr/bin/env python3
"""Run the E10--E15 first-round screen on the all-new Kaggle masks.

The runner keeps one immutable data fingerprint and forks every manual branch
from the same E10 23103-step structure checkpoint. E13 is held out when the
required FR-UNet probability files are incomplete. This makes a missing
probability shard visible in the status output instead of silently replacing it
with a binary mask.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from configuration import fingerprint
from data.fundus_manifest import atomic_json
from data.fives_four_methods import load_config, prepare
from pseudo_labels.jobs import RunLock


def read(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def gpu_available(gpu):
    """Avoid placing a job on a card already doing a high-utilization run."""
    try:
        output = subprocess.check_output([
            'nvidia-smi', f'--id={gpu}',
            '--query-gpu=utilization.gpu,memory.free', '--format=csv,noheader,nounits'
        ], text=True, timeout=5).strip()
        util, free = (int(value.strip()) for value in output.split(',', 1))
        return util < 90 and free >= 12000
    except (OSError, subprocess.SubprocessError, ValueError):
        return False


def make_plan(cfg, prepared, include_e13=False, only_resolution=False, only_e13=False):
    resolution_label = {768: 'E11-A', 1024: 'E11-B'}.get(cfg['image_size'], 'E10')
    pre_id = resolution_label + '_pretrain'
    pre = dict(id=pre_id, kind='pretrain_structure', method=resolution_label,
               variant='standard', count=None, steps=cfg['pretrain_epochs'] * prepared['counts']['kaggle_accepted'],
               deps=[], keep_structure_head=True)
    jobs = [pre]
    branches = [] if only_e13 else [(resolution_label + '_64', 'standard')]
    if not only_resolution and not only_e13:
        branches += [
            ('E12_A_64', 'cldice'),
            ('E12_B_64', 'structure_finetune'),
            ('E12_C_64', 'error_weighted'),
            ('E14_A_64', 'progressive'),
            ('E14_B_64', 'fixed_bn'),
            ('E14_C_64', 'mixed'),
        ]
    for name, variant in branches:
        jobs.append(dict(id=name, kind='finetune', method=name.split('_')[0], variant=variant,
                         count=64, steps=cfg['finetune_steps'], deps=[pre_id]))
    if include_e13:
        # E13 loss wiring is represented in the plan and is enabled only after
        # all probability shards have passed the manifest audit.
        e13_jobs=[]
        for suffix, variant in (('A','confidence_weighted'),('B','soft_probability')):
            pre13=f'E13_{suffix}_pretrain'
            e13_jobs.append(dict(id=pre13, kind='pretrain_'+variant, method=f'E13-{suffix}', variant=variant,
                                 count=None, steps=cfg['pretrain_epochs']*prepared['counts']['kaggle_accepted'], deps=[pre_id]))
            e13_jobs.append(dict(id=f'E13_{suffix}_64', kind='finetune', method=f'E13-{suffix}', variant='standard',
                                 count=64, steps=cfg['finetune_steps'], deps=[pre13]))
        jobs.extend(e13_jobs)
    # Every trained branch gets an identical frozen validation/test pass.
    training = list(jobs)
    for source in training:
        jobs.append(dict(id='evaluate_'+source['id'], kind='evaluate', method=source['method'],
                         variant=source['variant'], count=source['count'],
                         steps=sum(prepared['counts'][key+'_test'] for key in ('fives','drive','stare')),
                         source=source['id'], deps=[j['id'] for j in training]))
    return jobs


def worker(root, job_id):
    import torch
    from training.fives_four_methods import run_training, run_evaluation
    cfg = read(root/'config.json')
    prepared = read(root/'data/prepared.json')
    plan = read(root/'plan.json')
    job = next(item for item in plan['jobs'] if item['id'] == job_id)
    device = 'cuda:0' if os.environ.get('FIVES_E10_GPU', 'cpu') != 'cpu' else 'cpu'
    if device.startswith('cuda'):
        torch.cuda.set_device(0)
    try:
        stale_error = root/'jobs'/job_id/'error.txt'
        if stale_error.exists():
            stale_error.replace(root/'jobs'/job_id/'error.previous.txt')
        if job['kind'] == 'evaluate':
            run_evaluation(cfg, prepared, job, root, device)
        else:
            run_training(cfg, prepared, job, root, device, resume=True)
    except BaseException:
        folder = root/'jobs'/job_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise


def schedule(cfg, prepared, root, gpus, resume, include_e13, only_resolution=False, only_e13=False):
    jobs = make_plan(cfg, prepared, include_e13, only_resolution, only_e13)
    atomic_json(root/'plan.json', dict(jobs=jobs, gpus=gpus, config_hash=fingerprint(cfg),
                                       data_hash=prepared['data_hash']))
    states = {}
    active = {}
    stopping = False
    for job in jobs:
        folder = root/'jobs'/job['id']; folder.mkdir(parents=True, exist_ok=True)
        old = read(folder/'status.json')
        artifact = folder/('evaluation_result.json' if job['kind'] == 'evaluate' else 'training_result.json')
        if resume and old.get('state') == 'completed' and artifact.is_file():
            states[job['id']] = old
        else:
            states[job['id']] = dict(state='queued', updated_at=time.time())
            atomic_json(folder/'status.json', states[job['id']])

    def stop(signum, _frame):
        nonlocal stopping
        stopping = True
        for child, _, _, _ in active.values():
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while True:
        for gpu, (child, job, stream, began) in list(active.items()):
            code = child.poll()
            if code is None:
                continue
            stream.close()
            folder = root/'jobs'/job['id']
            artifact = folder/('evaluation_result.json' if job['kind'] == 'evaluate' else 'training_result.json')
            ok = code == 0 and artifact.is_file()
            states[job['id']] = dict(states[job['id']], state='completed' if ok else ('interrupted' if stopping else 'failed'),
                                     exit_code=code, elapsed=time.time()-began, finished_at=time.time())
            atomic_json(folder/'status.json', states[job['id']])
            print(f'{job["id"]}: {states[job["id"]]["state"]}', flush=True)
            del active[gpu]
        if stopping and not active:
            raise KeyboardInterrupt('已停止，可用 --resume 恢复')
        for gpu in gpus:
            if gpu in active or (gpu != 'cpu' and not gpu_available(gpu)):
                continue
            ready = next((j for j in jobs if states[j['id']]['state'] == 'queued' and
                          all(states[d]['state'] == 'completed' for d in j['deps'])), None)
            if ready is None:
                continue
            folder = root/'jobs'/ready['id']
            env = dict(os.environ, FIVES_E10_GPU=str(gpu), CUDA_VISIBLE_DEVICES=str(gpu),
                       PYTHONUNBUFFERED='1')
            stream = (folder/'console.log').open('a', encoding='utf-8', buffering=1)
            child = subprocess.Popen([sys.executable, '-B', '-u', str(Path(__file__).resolve()),
                                      '--worker', ready['id'], '--run-dir', str(root)],
                                     cwd=PROJECT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            began = time.time()
            states[ready['id']] = dict(state='running', pid=child.pid, gpu=gpu, started_at=began)
            atomic_json(folder/'status.json', states[ready['id']])
            active[gpu] = (child, ready, stream, began)
            print(f'GPU {gpu} -> {ready["id"]}', flush=True)
        if not active and not any(item['state'] == 'queued' for item in states.values()):
            break
        if not active:
            ready_exists = any(states[j['id']]['state'] == 'queued' and
                               all(states[d]['state'] == 'completed' for d in j['deps']) for j in jobs)
            if ready_exists:
                # A card can be temporarily occupied by an unrelated job.
                # Keep the scheduler alive and retry after it releases the card.
                time.sleep(10)
                continue
            raise RuntimeError('任务依赖无可执行节点')
        time.sleep(2)
    atomic_json(root/'server_status.json', dict(state='completed', finished_at=time.time()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=PROJECT/'config/fives_e10_e15_512.json')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--include-e13', action='store_true')
    parser.add_argument('--only-e11', action='store_true')
    parser.add_argument('--only-e13', action='store_true')
    parser.add_argument('--foreground', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--worker')
    args = parser.parse_args()
    if args.worker:
        worker(args.run_dir.resolve(), args.worker)
        return
    cfg = load_config(args.config, args.run_dir)
    root = Path(cfg['output_dir']).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not args.foreground:
        with (root/'server.log').open('a', encoding='utf-8') as log:
            child = subprocess.Popen([sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--foreground',
                                      *sys.argv[1:]], cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        print(f'已后台启动 PID={child.pid}\n结果目录 {root}\n进度 bash scripts/status_fives_e10_e15.sh {root} --watch 30')
        return
    with RunLock(root/'.run.lock'):
        atomic_json(root/'server_status.json', dict(state='preparing', pid=os.getpid(), started_at=time.time(),
                                                    gpus=args.gpus.split(','), config_hash=fingerprint(cfg)))
        prepared = prepare(cfg)
        if args.check_only:
            atomic_json(root/'server_status.json', dict(state='checked', finished_at=time.time()))
            return
        if args.include_e13:
            missing = []
            probability_root = PROJECT.parent/'kaggle(good)'/'FR_UNet_probabilities'
            for line in Path(prepared['paths']['kaggle']).read_text(encoding='utf-8-sig').splitlines():
                row = json.loads(line)
                image = Path(row['image_path'])
                candidate = probability_root/image.parent.name/(image.stem+'.npy')
                if not candidate.is_file():
                    missing.append(str(candidate))
            if missing:
                raise RuntimeError(f'E13 已阻止：缺失 {len(missing)} 个概率文件，首个 {missing[0]}。先完成 audit_fr_unet_probabilities.py')
        atomic_json(root/'server_status.json', dict(state='running', pid=os.getpid(), started_at=time.time(),
                                                    gpus=args.gpus.split(','), config_hash=fingerprint(cfg)))
        schedule(cfg, prepared, root, args.gpus.split(','), args.resume, args.include_e13, args.only_e11, args.only_e13)


if __name__ == '__main__':
    main()
