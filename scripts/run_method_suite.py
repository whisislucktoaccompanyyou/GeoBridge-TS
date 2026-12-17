#!/usr/bin/env python3
"""Launch independent RGB segmentation studies with a single data audit."""
from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing
import os
import platform
import shutil
import sys
import time
import tomllib
import traceback
from collections import Counter
from importlib.metadata import version
from itertools import product
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import torch

from data.fundus_manifest import atomic_json, write_manifest
from data.method_suite import audit_kaggle, make_cross_domain_rows
from data.suite_transforms import style_library
from model.method_suite import build_method_model
from pseudo_labels.jobs import RunLock
from training.method_suite import (DIRECTIONS, METHODS, initialize_weights, model_options,
                                   run_one)
from training.suite_reports import summarize
from training.suite_workbook import export_results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    local = PROJECT / 'config/method_suite.local.toml'
    parser.add_argument('--config', type=Path, default=local if local.is_file() else
                        PROJECT / 'config/method_suite.example.toml')
    parser.add_argument('--methods', nargs='+', default=['all'], choices=['all', *METHODS])
    parser.add_argument('--directions', nargs='+', default=['both'], choices=['both', *DIRECTIONS])
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument('--seed', type=int, default=2026)
    seeds.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--mode', choices=['sequential', 'multi_gpu', 'parallel'], default='sequential')
    parser.add_argument('--gpus', help='显式指定可见 GPU 编号，例如 0,1，每张卡一次一个任务')
    parser.add_argument('--device', help='cpu / cuda / cuda:0，默认自动选择')
    for key in ('drive-root', 'stare-images', 'stare-masks', 'kaggle-root',
                'kaggle-input-manifest', 'kaggle-pseudo-manifest', 'output-dir',
                'wnet-weights', 'e1-weights'):
        parser.add_argument('--'+key, type=Path)
    parser.add_argument('--kaggle-parts', nargs='+')
    parser.add_argument('--ema', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--check-only', '--data-check', action='store_true')
    parser.add_argument('--smoke', '--smoke-test', action='store_true',
                        help='使用隔离的 20+20+4 模拟数据、缩小网络并限制步数')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--keep-going', action='store_true', help='单项失败后记录错误并继续剩余任务')
    args = parser.parse_args(argv)
    if 'all' in args.methods:
        args.methods = list(METHODS)
    if 'both' in args.directions:
        args.directions = list(DIRECTIONS)
    args.seeds = args.seeds or [args.seed]
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error('种子必须在 [0, 2**32) 内')
    if any(len(set(values)) != len(values) for values in (args.methods, args.directions, args.seeds)):
        parser.error('方法、方向或种子重复')
    if args.gpus and (not all(v.isdigit() for v in args.gpus.split(',')) or args.device):
        parser.error('--gpus 需要逗号分隔的 GPU 编号，不能与 --device 同用')
    args.gpus = [int(x) for x in args.gpus.split(',')] if args.gpus else []
    if len(set(args.gpus)) != len(args.gpus):
        parser.error('GPU 不能重复')
    if args.mode != 'sequential' and len(args.gpus) < 2:
        parser.error('并行模式必须显式指定至少两张不同 GPU，例如 --gpus 0,1')
    if args.mode == 'sequential' and len(args.gpus) > 1:
        parser.error('指定多卡请使用 --mode multi_gpu')
    return args


def configuration(args):
    path = args.config.resolve()
    with path.open('rb') as stream:
        cfg = tomllib.load(stream)
    cfg['mock'] = args.smoke
    for section, key, attr in [
            *(('paths', k, k) for k in cfg['paths']),
            ('model', 'wnet_pretrained_weights', 'wnet_weights'),
            ('model', 'e1_weights', 'e1_weights')]:
        override = getattr(args, attr, None)
        value = cfg[section][key]
        if override:
            cfg[section][key] = str(override.expanduser().resolve())
        elif value:
            cfg[section][key] = str((path.parent / Path(value).expanduser()).resolve())
    paths, data, train = cfg['paths'], cfg['data'], cfg['training']
    if args.ema is not None:
        train['ema_enabled'] = args.ema
    if args.kaggle_parts:
        data['kaggle_parts'] = args.kaggle_parts
    if args.smoke:
        paths.update(output_dir=str(Path(paths['output_dir']) / 'smoke'),
                     kaggle_input_manifest='', kaggle_pseudo_manifest='')
        data.update(kaggle_parts=['part_01'], full_image_size=32, patch_size=32)
        cfg['model'].update(base_channels=2, depth=2)
        train.update(epochs=1, steps_per_epoch=2, checkpoint_every_steps=1,
                     pseudo_pretrain_epochs=1, self_supervised_epochs=1)
    else:
        missing = [key for key in ('drive_root', 'stare_images', 'stare_masks', 'output_dir')
                   if not paths.get(key)]
        if missing:
            raise ValueError(f'请在 {path} 或命令行指定 {", ".join(missing)}')
    for key in ('epochs', 'steps_per_epoch', 'checkpoint_every_steps', 'pseudo_pretrain_epochs',
                'self_supervised_epochs', 'structure_min_pixels'):
        if not isinstance(train[key], int) or train[key] < 1:
            raise ValueError(f'{key} 必须为正整数')
    if cfg['model']['depth'] < 1 or cfg['model']['base_channels'] < 1:
        raise ValueError('模型宽度与深度应为正整数')
    factor = 2 ** cfg['model']['depth']
    for key in ('full_image_size', 'patch_size'):
        if data[key] < 2*factor or data[key] % factor:
            raise ValueError(f'{key} 应至少为 {2*factor} 且可被 {factor} 整除')
    if not 0 < data['patch_overlap'] < 1 or not 0 <= data['near_duplicate_distance'] <= 64:
        raise ValueError('滑窗重叠率或感知哈希距离非法')
    if not 0 <= train['ema_decay'] < 1 or not 0 < train['style_strength'] <= 1:
        raise ValueError('EMA 衰减或风格强度非法')
    if not 0 < train['gamma_range'][0] < train['gamma_range'][1] or min(
            train[k] for k in ('structure_distance_radius', 'learning_rate', 'structure_loss_weight',
                               'pseudo_loss_weight', 'ssl_noise_std')) <= 0:
        raise ValueError('增强或训练参数非法')
    return cfg


def prepare(args, cfg, root):
    paths = cfg['paths']
    if args.smoke:
        from data.suite_smoke import make_suite_fixture
        paths.update(make_suite_fixture(root / '_fixture'))
    by_direction, report = {}, {}
    for direction in args.directions:
        rows = make_cross_domain_rows(paths['drive_root'], paths['stare_images'],
                                      paths['stare_masks'], direction, root / 'data',
                                      cfg['data']['split_seed'])
        by_direction[direction] = rows
        report[direction] = dict(Counter(r['split'] for r in rows))
        write_manifest(root / 'data' / (direction+'.jsonl'), rows)
    pools = {METHODS[m].pool for m in args.methods}
    images, pairs, styles = [], [], []
    if 'xp' in pools or 'x' in pools:
        # Any one direction already contains all 40 reference images.
        images, pairs, report['kaggle'] = audit_kaggle(
            cfg, rows, root / 'data' / 'kaggle', 'x' in pools, 'xp' in pools)
    if 'style_kaggle' in args.methods and not args.check_only:
        styles = style_library(images, root / 'data' / 'styles.json')
    atomic_json(root / 'data' / 'report.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    records = {}
    for name in args.methods:
        if not (name.startswith('wnet_') or name == 'pseudo_pretrain'):
            continue
        try:
            records[name] = initialize_weights(build_method_model(name, **model_options(cfg)),
                                               cfg, name, pairs)
        except Exception as exc:
            records[name] = dict(status='error', error=str(exc), model=cfg['model'])
            atomic_json(root / 'weights_check.json', records)
            raise
    atomic_json(root / 'weights_check.json', records)
    return by_direction, {'manual': [], 'xp': pairs, 'x': images}, styles


def _worker(tasks, device, cfg, prepared, resume, environment):
    if cfg['mock']:
        torch.set_num_threads(1)
    if device.startswith('cuda'):
        torch.cuda.set_device(torch.device(device).index or 0)
    by_direction, pools, styles = prepared
    failures = []
    for method, direction, seed in tasks:
        job = dict(cfg, method=method, direction=direction, seed=seed)
        root = Path(cfg['paths']['output_dir']) / method / direction / f'seed_{seed}'
        root.mkdir(parents=True, exist_ok=True)
        started = time.time()
        status = dict(state='running', started_at=started, updated_at=started,
                      pid=os.getpid(), device=device)
        atomic_json(root / 'task_status.json', status)
        print(f'[{device}] {method} {direction} seed={seed}', flush=True)
        try:
            with (root / 'console.log').open('a', encoding='utf-8', buffering=1) as stream:
                with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                    run_one(job, by_direction[direction], pools[METHODS[method].pool],
                            styles if method == 'style_kaggle' else [], device, resume, environment)
            status.update(state='completed')
        except Exception:
            error = traceback.format_exc()
            (root / 'error.txt').write_text(error, encoding='utf-8')
            status.update(state='failed', error=error)
            failures.append((method, direction, seed))
            if not environment.get('keep_going'):
                raise
            print(f'失败 {root}，详见 error.txt；继续下一项', flush=True)
        finally:
            status.update(updated_at=time.time(), elapsed=time.time()-started)
            atomic_json(root / 'task_status.json', status)
            if device.startswith('cuda'):
                torch.cuda.empty_cache()
    if failures:
        raise RuntimeError(f'队列中 {len(failures)} 项失败：{failures}')


def queues(args):
    tasks = list(product(args.methods, args.directions, args.seeds))
    if args.gpus:
        devices = [f'cuda:{i}' for i in args.gpus]
    else:
        devices = [args.device or ('cpu' if args.smoke or not torch.cuda.is_available() else 'cuda:0')]
    return [(device, tasks[i::len(devices)]) for i, device in enumerate(devices) if i < len(tasks)]


def launch(args, cfg, prepared, environment):
    groups = queues(args)
    for name, _ in groups:
        device = torch.device(name)
        if device.type not in ('cpu', 'cuda'):
            raise ValueError('--device 请指定 cpu 或 cuda:N')
        if device.type == 'cuda' and (device.index or 0) >= torch.cuda.device_count():
            raise RuntimeError(f'没有可用的 {name}')
    shared = (cfg, prepared, args.resume, environment)
    if len(groups) == 1:
        device, tasks = groups[0]
        previous_threads = torch.get_num_threads()
        try:
            if cfg['mock']:
                torch.set_num_threads(1)
            _worker(tasks, device, *shared)
        finally:
            torch.set_num_threads(previous_threads)
        return
    # Spawn one serial queue per GPU. No Cartesian product is reconstructed in a child.
    ctx = multiprocessing.get_context('spawn')
    children = []
    try:
        for device, tasks in groups:
            process = ctx.Process(target=_worker, args=(tasks, device, *shared))
            process.start()
            children.append(process)
        exported = -1
        while any(p.is_alive() for p in children):
            for process in children:
                process.join(timeout=.5)
            count = len(list(Path(cfg['paths']['output_dir']).glob('*/*/seed_*/test/summary.json')))
            if count != exported and count:
                export_bundle(cfg['paths']['output_dir'])
                exported = count
            time.sleep(1)
        if any(p.exitcode for p in children):
            raise RuntimeError(f'GPU 任务队列失败，退出码 {[p.exitcode for p in children]}')
    finally:
        for process in children:
            if process.is_alive():
                process.terminate()
                process.join()


def export_bundle(root):
    root = Path(root)
    rows = summarize(root)
    workbook = export_results(root, rows) if rows else None
    from datetime import datetime
    from zoneinfo import ZoneInfo
    lines = ['# 七种方法双向实验结果', '',
             f'更新时间：{datetime.now(ZoneInfo("Asia/Shanghai")):%Y-%m-%d %H:%M:%S}（北京时间）', '',
             '7 个主方法 + 纯人工基线 + 5 个消融对照，各方向独立训练。', '',
             '[Excel 完整结果](method_suite_results.xlsx) · [CSV 汇总](dataset_summary.csv)', '',
             '| 方法 | 方向 | 种子 | 模拟 | 图数 | Dice | IoU | clDice | Precision | Recall | >70% |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    def number(value):
        return '' if value is None else f'{value:.4f}'
    for row in rows:
        lines.append('| ' + ' | '.join(str(row[k]) for k in ('method', 'direction', 'seed', 'mock', 'n'))
                     + ' | ' + ' | '.join(number(row[k]) for k in ('dice', 'iou', 'cldice', 'precision', 'recall'))
                     + f' | {row["dice_over_070"]} |')
    lines += ['', '差值、全部十项指标及逐图结果见 Excel / CSV。缺少的任务不会填入模拟或历史数值。', '',
              '## 失败任务', '']
    if not rows:
        lines.insert(4, '尚无已完成的测试任务；完成首项后自动生成 Excel。')
    failures = []
    for path in sorted(root.glob('*/*/seed_*/task_status.json')):
        status = json.loads(path.read_text(encoding='utf-8'))
        if status['state'] == 'failed':
            relative = path.parent.relative_to(root)
            failures.append(f'- [{relative}]({relative}/error.txt)：{status["error"].strip().splitlines()[-1]}')
    lines += failures or ['当前未记录失败任务。尚未完成的任务请通过进度命令查看。']
    lines += ['', '每项目录保留 console.log、配置、权重、训练曲线、test/metrics.csv、概率图和误差图。', '']
    temporary = root / 'README.md.tmp'
    temporary.write_text('\n'.join(lines), encoding='utf-8')
    temporary.replace(root / 'README.md')
    return workbook


def main(argv=None):
    args = parse_args(argv)
    cfg = configuration(args)
    root = Path(cfg['paths']['output_dir'])
    env = dict(argv=[sys.executable, str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)],
               cwd=os.getcwd(), platform=platform.platform(), python=sys.version,
               packages={k: version(k) for k in ('torch', 'numpy', 'Pillow', 'scipy', 'scikit-image')},
               cuda=torch.version.cuda, visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    env['keep_going'] = args.keep_going
    with RunLock(root / '.suite.lock'):
        if not args.resume and any(root.glob('*/*/seed_*/config.json')):
            raise FileExistsError(f'{root} 已有训练任务，请用 --resume 或新输出目录')
        snapshot = root / ('source_resume_'+str(time.time_ns()) if args.resume else 'source')
        for directory in ('scripts', 'training', 'data', 'model', 'pseudo_labels'):
            for source in (PROJECT / directory).rglob('*.py'):
                target = snapshot / source.relative_to(PROJECT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        shutil.copy2(PROJECT / 'configuration.py', snapshot / 'configuration.py')
        atomic_json(root / 'launch.json', env)
        plan = dict(started_at=time.time(), state='preparing', mock=cfg['mock'],
                    pid=os.getpid(), config=cfg, queues=[dict(device=d, tasks=t) for d, t in queues(args)])
        atomic_json(root / 'suite_status.json', plan)
        try:
            prepared = prepare(args, cfg, root)
            plan['pool_sizes'] = {k: len(v) for k, v in prepared[1].items()}
            plan['state'] = 'checked' if args.check_only else 'running'
            atomic_json(root / 'suite_status.json', plan)
            if args.check_only:
                return
            launch(args, cfg, prepared, env)
            plan['state'] = 'completed'
        except BaseException:
            plan.update(state='failed', error=traceback.format_exc())
            raise
        finally:
            plan['updated_at'] = time.time()
            atomic_json(root / 'suite_status.json', plan)
            if not args.check_only:
                original_error = sys.exc_info()[0]
                try:
                    print(f'实验结果表 {export_bundle(root)}', flush=True)
                except Exception:
                    plan.update(state='failed', export_error=traceback.format_exc())
                    atomic_json(root / 'suite_status.json', plan)
                    if original_error is None:
                        raise
                    traceback.print_exc()


if __name__ == '__main__':
    main()
