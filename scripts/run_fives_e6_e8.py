"""Prepare, schedule, evaluate and report the isolated FIVES E6–E8 study."""
import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(key, '2')

from configuration import fingerprint
from data.fives_e6_e8 import load_config, prepare, read
from data.fives_four_methods import read_jsonl
from data.fundus_manifest import atomic_json
from pseudo_labels.jobs import RunLock
from scripts.run_fives_four_methods import schedule_jobs


def snapshot(root):
    target = root/('source_'+str(time.time_ns()))
    for name in ['configuration.py', 'requirements.txt', 'config/fives_e6_e8.json',
                 'scripts/run_fives_e6_e8.py', 'scripts/run_fives_four_methods.py']:
        (target/name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(PROJECT/name, target/name)
    for folder in ('data', 'model', 'training', 'pseudo_labels'):
        for src in (PROJECT/folder).glob('*.py'):
            (target/folder).mkdir(exist_ok=True)
            shutil.copy2(src, target/folder/src.name)
    return str(target)


def worker(root, job_id):
    import torch
    from training.fives_e6_e8 import execute
    folder = root/'jobs'/job_id
    try:
        cfg, data, plan = (read(root/name) for name in ('config.json', 'data/prepared.json', 'plan.json'))
        if plan['config_hash'] != fingerprint(cfg) or plan['data_hash'] != data['data_hash']:
            raise ValueError('运行计划与数据不一致')
        job = next(j for j in plan['jobs'] if j['id'] == job_id)
        device = 'cpu' if os.environ['FIVES_WORKER_GPU'] == 'cpu' else 'cuda:0'
        if device != 'cpu':
            torch.cuda.set_device(0)
        execute(cfg, data, job, root, device)
    except BaseException:
        (folder/'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise


def simulate(cfg, data, jobs, root, resume):
    """Use a single CPU process for the miniature run, including the test barrier."""
    from training.fives_e6_e8 import execute
    from training.fives_teacher import evaluate_teacher, mock_manifest
    for job in jobs:
        folder = root/'jobs'/job['id']
        status = folder/'status.json'
        artifact = folder/('evaluation_result.json' if job['kind']=='evaluate' else 'training_result.json')
        if resume and artifact.exists() and read(artifact)['data_hash'] == data['data_hash']:
            atomic_json(status, dict(state='completed'))
            continue
        atomic_json(status, dict(state='running'))
        try:
            execute(cfg, data, job, root, 'cpu')
        except BaseException:
            atomic_json(status, dict(state='failed', error=traceback.format_exc()))
            raise
        atomic_json(status, dict(state='completed'))
    if any(job['kind'] == 'evaluate' for job in jobs):
        evaluate_teacher(root, data, mock_manifest(data, root))


def inspect(root):
    print(read(root/'server_status.json'))
    statuses = list((root/'jobs').glob('*/status.json'))
    print(dict(Counter(read(p)['state'] for p in statuses)))
    for p in statuses:
        state = read(p)
        if state['state'] in ('running', 'failed', 'interrupted'):
            progress = p.with_name('progress.json')
            print(p.parent.name, state, read(progress) if progress.exists() else '')
    if (root/'prepare_progress.json').is_file():
        print(read(root/'prepare_progress.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    parser.add_argument('--run-dir', type=Path, help=argparse.SUPPRESS)
    mode = parser.add_mutually_exclusive_group()
    parser.add_argument('--resume', action='store_true')
    mode.add_argument('--screen-only', action='store_true',
                      help='仅共享预训练和低标注训练，不运行测试。之后用 --resume 补齐')
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--status', action='store_true')
    mode.add_argument('--export-only', action='store_true')
    mode.add_argument('--teacher-only', type=Path, metavar='PREDICTIONS_JSON')
    args = parser.parse_args()
    if args.worker:
        return worker(args.run_dir, args.worker)
    cfg = load_config(args.config, args.output_dir, args.smoke)
    root = Path(cfg['output_dir'])
    if args.status:
        return inspect(root)
    gpus = ['cpu'] if args.smoke else args.gpus.split(',')
    if len(set(gpus)) != len(gpus) or any(not g.isdigit() and g != 'cpu' for g in gpus):
        parser.error('GPU 编号不可重复，例如 0,1')
    if (root/'config.json').exists() and read(root/'config.json') != cfg:
        raise ValueError('已有其他运行配置，请指定新目录')
    import torch
    from training.fives_e6_e8 import make_plan, scaling_control
    from training.fives_e6_e8_reports import export
    from training.fives_teacher import evaluate_teacher
    torch.set_num_threads(1)
    with RunLock(root/'.run.lock'):
        if args.export_only:
            print(export(root))
            return
        training = not args.check_only and not args.teacher_only
        if training and not args.resume and any((root/'jobs').glob('*/status.json')):
            raise FileExistsError('已有任务，请使用 --resume 或新的运行目录')
        if training and any(g != 'cpu' and int(g) >= torch.cuda.device_count() for g in gpus):
            raise ValueError('指定的 GPU 不可用')
        status = dict(state='preparing', pid=os.getpid(), started_at=time.time(), gpus=gpus,
                      mock=args.smoke, source_snapshot=snapshot(root))
        status_path = root/('teacher_status.json' if args.teacher_only else 'server_status.json')
        atomic_json(status_path, status)
        try:
            data = prepare(cfg)
            full_plan = make_plan(cfg, data)
            screen = [j for j in full_plan if j['kind'] != 'evaluate' and j['count'] != max(cfg['counts'])]
            jobs = screen if args.screen_only else full_plan
            plan = dict(jobs=jobs, gpus=gpus, config_hash=fingerprint(cfg), data_hash=data['data_hash'])
            if (root/'plan.json').exists():
                previous = read(root/'plan.json')
                if (previous['jobs'] not in (full_plan, screen) or
                        any(plan[k] != previous[k] for k in ('config_hash', 'data_hash'))):
                    raise ValueError('任务或数据指纹已改变')
            if training or not (root/'plan.json').exists():
                atomic_json(root/'plan.json', plan)
            print(root, data['counts'], flush=True)
            if args.teacher_only:
                evaluate_teacher(root, data, args.teacher_only.resolve())
                print(export(root))
                status['state'] = 'completed'
            else:
                scaling_control(read_jsonl(data['paths']['validation']), root/'data')
                if args.check_only:
                    status['state'] = 'checked'
                    return
                status['state'] = 'running'
                atomic_json(status_path, status)
                if args.smoke:
                    simulate(cfg, data, jobs, root, args.resume)
                else:
                    schedule_jobs(cfg, data, root, gpus, args.resume, jobs, Path(__file__).resolve(),
                                  lambda _: None)
                if args.screen_only:
                    status['state'] = 'screened'
                else:
                    print(export(root))
                    status['state'] = 'completed'
        except BaseException:
            status.update(state='failed', error=traceback.format_exc())
            raise
        finally:
            status.update(finished_at=time.time())
            atomic_json(status_path, status)


if __name__ == '__main__':
    main()
