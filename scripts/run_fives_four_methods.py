#!/usr/bin/env python3
"""Run the approved six-label-budget, four-method FIVES study on two GPUs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
for key,value in [('OMP_NUM_THREADS','2'),('MKL_NUM_THREADS','2'),('OPENBLAS_NUM_THREADS','1')]:
    os.environ.setdefault(key,value)

from configuration import fingerprint
from data.fundus_manifest import atomic_json
from data.fives_four_methods import load_config,prepare
from pseudo_labels.jobs import RunLock


def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}


def worker(root,job_id):
    import torch
    from training.fives_four_methods import run_training,run_evaluation
    cfg=read(root/'config.json');prepared=read(root/'data/prepared.json');plan=read(root/'plan.json')
    job=next(j for j in plan['jobs'] if j['id']==job_id)
    torch.set_num_threads(2 if not cfg['mock'] else 1)
    device='cuda:0' if os.environ.get('FIVES_WORKER_GPU')!='cpu' else 'cpu'
    if device.startswith('cuda'):torch.cuda.set_device(0)
    try:
        if job['kind']=='evaluate':run_evaluation(cfg,prepared,job,root,device)
        else:run_training(cfg,prepared,job,root,device,resume=True)
    except BaseException:
        (root/'jobs'/job_id/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise


def snapshot(root):
    target=root/('source_'+str(time.time_ns()))
    for name in ('configuration.py','data/fives_four_methods.py','data/local_fundus.py',
                 'data/method_suite.py','data/paired_pseudo.py','data/suite_transforms.py',
                 'model/method_suite.py','model/ema_teacher.py','training/checkpoints.py',
                 'training/losses.py','training/evaluation.py','training/suite_reports.py',
                 'training/fives_four_methods.py','training/fives_four_reports.py',
                 'scripts/run_fives_four_methods.py','scripts/status_fives_four_methods.py',
                 'scripts/start_fives_four_methods.sh','scripts/status_fives_four_methods.sh'):
        p=PROJECT/name
        if p.exists():
            q=target/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
    return str(target)


def schedule(cfg,prepared,root,gpus,resume):
    from training.fives_four_methods import make_plan
    from training.fives_four_reports import export
    jobs=make_plan(cfg,prepared)
    schedule_jobs(cfg,prepared,root,gpus,resume,jobs,Path(__file__).resolve(),export)


def schedule_jobs(cfg,prepared,root,gpus,resume,jobs,entry,export):
    if not resume and any((root/'jobs').glob('*/status.json')):
        raise FileExistsError('已有任务记录，请用 --resume 或新的输出目录')
    plan=dict(jobs=jobs,gpus=gpus,config_hash=fingerprint(cfg),data_hash=prepared['data_hash'])
    atomic_json(root/'plan.json',plan)
    states={};active={};stopping=False
    for job in jobs:
        folder=root/'jobs'/job['id'];folder.mkdir(parents=True,exist_ok=True)
        old=read(folder/'status.json')
        artifact=folder/('evaluation_result.json' if job['kind']=='evaluate' else 'training_result.json')
        if resume and old.get('state')=='completed' and artifact.is_file():
            if read(artifact).get('data_hash')!=prepared['data_hash']:raise ValueError('恢复任务的数据指纹不一致')
            states[job['id']]=old
        else:
            states[job['id']]=dict(state='queued',updated_at=time.time())
            atomic_json(folder/'status.json',states[job['id']])
    def stop(signum,_frame):
        nonlocal stopping
        stopping=True
        for child,_,_,_ in active.values():
            try:
                if os.name=='nt':child.terminate()
                else:os.killpg(child.pid,signum)
            except ProcessLookupError:pass
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    export(root)
    try:
        while True:
            changed=False
            for gpu,(child,job,stream,began) in list(active.items()):
                code=child.poll()
                if code is None:continue
                stream.close();folder=root/'jobs'/job['id']
                artifact=folder/('evaluation_result.json' if job['kind']=='evaluate' else 'training_result.json')
                ok=code==0 and artifact.is_file()
                state=dict(states[job['id']],state='completed' if ok else 'interrupted' if stopping else 'failed',
                           exit_code=code,finished_at=time.time(),elapsed=time.time()-began,updated_at=time.time())
                if not ok:state['error']=read_error(folder)
                states[job['id']]=state;atomic_json(folder/'status.json',state)
                print(f'{job["id"]}: {state["state"]}, {state["elapsed"]:.1f}s',flush=True)
                del active[gpu];changed=True
            if stopping:
                if not active:raise KeyboardInterrupt('用户停止，使用 --resume 恢复')
                time.sleep(.5);continue
            for gpu in gpus:
                if gpu in active:continue
                ready=next((j for j in jobs if states[j['id']]['state']=='queued' and
                            all(states[d]['state']=='completed' for d in j['deps'])),None)
                if ready is None:continue
                folder=root/'jobs'/ready['id']
                env=dict(os.environ,FIVES_WORKER_GPU=str(gpu))
                if gpu!='cpu':env['CUDA_VISIBLE_DEVICES']=str(gpu)
                stream=(folder/'console.log').open('a',encoding='utf-8',buffering=1)
                child=subprocess.Popen([sys.executable,'-B','-u',str(entry),
                       '--worker',ready['id'],'--run-dir',str(root)],cwd=PROJECT,env=env,
                       stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                began=time.time()
                state=dict(state='running',pid=child.pid,gpu=gpu,started_at=began,updated_at=began)
                states[ready['id']]=state;atomic_json(folder/'status.json',state)
                active[gpu]=(child,ready,stream,began)
                print(f'GPU {gpu} -> {ready["id"]}',flush=True);changed=True
            # Failure blocks dependent jobs, while unrelated jobs still finish.
            for job in jobs:
                if states[job['id']]['state']=='queued' and any(states[d]['state'] in ('failed','blocked','interrupted') for d in job['deps']):
                    state=dict(state='blocked',error='依赖失败，修复后 --resume',updated_at=time.time())
                    states[job['id']]=state;atomic_json(root/'jobs'/job['id']/'status.json',state);changed=True
            if changed:export(root)
            if not active and not any(s['state']=='queued' for s in states.values()):break
            if not active:raise RuntimeError('任务依赖无可执行节点')
            time.sleep(2)
    finally:
        for child,_,stream,_ in active.values():
            if child.poll() is None:
                try:
                    if os.name=='nt':child.terminate()
                    else:os.killpg(child.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    if os.name=='nt':child.kill()
                    else:os.killpg(child.pid,signal.SIGKILL)
                    child.wait()
            stream.close()
        export(root)
    if any(s['state']!='completed' for s in states.values()):
        raise RuntimeError('部分任务未完成，详见进度和各任务 error.txt，修复后 --resume')


def read_error(folder):
    p=folder/'error.txt'
    if p.exists():return p.read_text(encoding='utf-8')[-16000:]
    p=folder/'console.log'
    return p.read_text(encoding='utf-8')[-16000:] if p.exists() else '工作进程退出且未生成结果'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--gpus',default='0,1')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--foreground',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--export-only',action='store_true')
    parser.add_argument('--worker')
    args=parser.parse_args()
    if args.worker:
        if not args.run_dir:parser.error('--worker 要求 --run-dir')
        return worker(args.run_dir.resolve(),args.worker)
    cfg=load_config(args.config,args.output_dir,args.smoke)
    root=Path(cfg['output_dir']);root.mkdir(parents=True,exist_ok=True)
    if args.export_only:
        from training.fives_four_reports import export
        print(export(root));return
    gpus=args.gpus.split(',')
    if any(not g.isdigit() and g!='cpu' for g in gpus) or len(set(gpus))!=len(gpus):
        parser.error('--gpus 需要不重复的编号，例如 0,1；CPU检查可用 cpu')
    if not args.foreground:
        try:
            with RunLock(root/'.run.lock'):pass
        except BlockingIOError:
            print(f'已在运行，查看 bash scripts/status_fives_four_methods.sh "{root}"');return
        with (root/'server.log').open('a',encoding='utf-8') as log:
            child=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),
                      '--foreground',*sys.argv[1:]],cwd=PROJECT,stdin=subprocess.DEVNULL,
                      stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        time.sleep(1)
        if child.poll() is not None and child.returncode:
            raise SystemExit(f'后台启动失败，请查看 {root/"server.log"}')
        print(f'已后台启动 PID={child.pid}\n结果目录 {root}\n进度 bash scripts/status_fives_four_methods.sh --watch 30',flush=True)
        return
    with RunLock(root/'.run.lock'):
        if any(g!='cpu' for g in gpus):
            import torch
            for g in gpus:
                if g!='cpu' and int(g)>=torch.cuda.device_count():raise RuntimeError(f'没有可见 GPU {g}')
        status=dict(state='preparing',pid=os.getpid(),started_at=time.time(),gpus=gpus,mock=cfg['mock'],
                    config_hash=fingerprint(cfg),command=[sys.executable,*sys.argv])
        atomic_json(root/'server_status.json',status)
        status['source_snapshot']=snapshot(root);atomic_json(root/'server_status.json',status)
        try:
            prepared=prepare(cfg)
            if args.check_only:
                status['state']='checked'
            else:
                status['state']='running';atomic_json(root/'server_status.json',status)
                schedule(cfg,prepared,root,gpus,args.resume)
                status['state']='completed'
            status['exit_code']=0
        except BaseException:
            status.update(state='failed',exit_code=1,error=traceback.format_exc());raise
        finally:
            status['finished_at']=time.time();atomic_json(root/'server_status.json',status)


if __name__=='__main__':main()
