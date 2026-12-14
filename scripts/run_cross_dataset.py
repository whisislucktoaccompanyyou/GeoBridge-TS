#!/usr/bin/env python3
"""Train independent full ABC experiments with DRIVE/STARE evaluation."""
import argparse
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import torch
from PIL import Image

from configuration import execution_config, public_config, validate_local
from data.cross_dataset import labeled_rows
from data.fundus_manifest import atomic_json, write_manifest
from data.local_fundus import kaggle_images, prepare_local_data
from data.paired_pseudo import load_sample
from pseudo_labels.jobs import RunLock
from scripts.run_kaggle_feedback import (Progress, config_for, evaluate_on_drive,
                                          message, positive, synthesis_comparison)
from training.stages import Pipeline


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def check(args, cfg):
    inputs = kaggle_images(args.kaggle_root.resolve(), args.kaggle_parts)
    counts = Counter()
    for index, (photo, mask) in enumerate(inputs, 1):
        with Image.open(photo) as image:
            size = image.size
            if image.getexif().get(274, 1) in (5, 6, 7, 8):
                size = size[::-1]
        if mask.is_file():
            with Image.open(mask) as label:
                if label.size != size or label.mode not in ('1', 'L', 'P') or label.getexif().get(274, 1) != 1:
                    raise ValueError(f'伪标签尺寸、通道或方向有误 {mask}')
            counts['paired_files'] += 1
        else:
            counts['missing_masks'] += 1
        if index % 1000 == 0 or index == len(inputs):
            message(f'检查文件头与配对 {index}/{len(inputs)}')
    if not counts['paired_files']:
        raise ValueError('没有找到可用的伪标签配对文件')
    with tempfile.TemporaryDirectory(prefix='geobridge_check_') as folder:
        rows = labeled_rows(args.experiment, args.drive_root.resolve(), args.stare_images.resolve(),
                            args.stare_masks.resolve(), Path(folder), cfg['seed'])
        for row in rows:
            load_sample(row, cfg['data']['image_size'], target='gt_mask_path')
        splits = Counter(row['sample_id'].split('_')[0]+'_'+row['split'] for row in rows)
    if not torch.cuda.is_available():
        raise RuntimeError('当前 Python 或所选 GPU 无法使用 CUDA')
    device = torch.device(args.device)
    free, _ = torch.cuda.mem_get_info(device)
    total_updates = args.g0_steps+args.warmup_steps+args.bridge_steps+2*args.student_steps
    message(json.dumps(dict(kaggle_images=len(inputs), **counts, labeled_splits=dict(splits),
        training_updates=total_updates,
        budgets=dict(g0=args.g0_steps, warmup=args.warmup_steps, bridge=args.bridge_steps,
                     student_per_round=args.student_steps, feedback_rounds=2),
        gpu=torch.cuda.get_device_name(device), free_memory_gib=round(free/1024**3, 2),
        run_dir=str(args.run_dir.resolve())), ensure_ascii=False))
    message('检查通过。完整伪标签像素质检和 FOV 导入将在数据准备阶段执行。')


def prepare(args, cfg):
    cache = args.kaggle_cache.resolve()
    inputs = kaggle_images(args.kaggle_root.resolve(), args.kaggle_parts)
    if not (cache/'import_report.json').is_file():
        cached_cfg = config_for(SimpleNamespace(**{**vars(args), 'run_dir': cache}))
        def import_update(info):
            atomic_json(args.run_dir.resolve()/'progress.json', dict(state='running',
                        scope='数据准备', training_updates_done=0,
                        training_updates_total=args.g0_steps+args.warmup_steps+args.bridge_steps+2*args.student_steps,
                        **info))
        import_progress = Progress([('导入数据和检查伪标签', (len(inputs), .4))],
                                   scope='数据准备', on_update=import_update)
        name = '导入数据和检查伪标签'
        prepare_local_data(cached_cfg, inputs, args.drive_root.resolve()/'training',
                           args.workers, import_progress.report(name))
        import_progress.finish(name)
    expected = {str(image.resolve()) for image, _ in inputs}
    original = [row for row in read_rows(cache/'input.jsonl') if not row.get('gt_mask_path')]
    if {row['image_path'] for row in original} != expected:
        raise ValueError('Kaggle 缓存与所选批次原图不匹配，请指定独立 --kaggle-cache')
    accepted = read_rows(cache/'accepted.jsonl')
    if args.experiment == 'round_joint':
        if not args.round_selection:
            raise ValueError('round_joint 需要 --round-selection 指定圆形筛选 JSON')
        selection = json.loads(args.round_selection.read_text(encoding='utf-8'))
        if selection['kaggle_root'] != str(args.kaggle_root.resolve()):
            raise ValueError('圆形筛选来源与 Kaggle 路径不一致')
        selected = set(selection['complete_sample_ids'])
        original = [row for row in original if row['sample_id'] in selected]
        accepted = [row for row in accepted if row['sample_id'] in selected]
    if not accepted:
        raise ValueError('没有可用 Kaggle 伪标签配对')
    run = args.run_dir.resolve()
    labeled = labeled_rows(args.experiment, args.drive_root.resolve(), args.stare_images.resolve(),
                           args.stare_masks.resolve(), run, cfg['seed'])
    write_manifest(cfg['paths']['input_manifest'], labeled+original)
    write_manifest(cfg['paths']['accepted_manifest'], accepted)
    counts = Counter(row['sample_id'].split('_')[0]+'_'+row['split'] for row in labeled)
    qc = json.loads((cache/'import_report.json').read_text(encoding='utf-8'))
    report = dict(experiment=args.experiment, kaggle_parts=args.kaggle_parts,
                  kaggle_images=len(original), mask_qc=qc,
                  accepted_masks=len(accepted), labeled_splits=dict(counts),
                  kaggle_cache=str(cache), drive_test_source='DRIVE/training/1st_manual',
                  note='Local official DRIVE test has no vessel annotations. STARE FOV is estimated from RGB.')
    atomic_json(run/'import_report.json', report)
    message(json.dumps(report, ensure_ascii=False))
    cache_config = cache/'launch_config.json'
    if cache_config.is_file():
        previous = json.loads(cache_config.read_text(encoding='utf-8'))
        if previous['data'] == cfg['data']:
            # These rows retain the cache's exact mask hashes and transforms.
            geometry = run/'geometry'
            geometry.mkdir(exist_ok=True)
            for row in accepted:
                source = cache/'geometry'/(row['sample_id']+'.npy')
                target = geometry/source.name
                if source.is_file() and not target.exists():
                    os.link(source, target)


def run(args):
    cfg = config_for(args)
    cfg['experiment'] = args.experiment
    cfg['training']['device'] = args.device
    cfg['training']['teacher_initialization'] = 'best'
    validate_local(cfg)
    if args.check_only:
        check(args, cfg)
        return
    run_dir = args.run_dir.resolve()
    with RunLock(run_dir/'training.lock'):
        status = run_dir/'status.json'
        def update(state, phase, **details):
            atomic_json(status, dict(state=state, phase=phase, **details,
                        time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
        try:
            launch = dict(config=public_config(cfg), kaggle_root=str(args.kaggle_root.resolve()),
                          drive_root=str(args.drive_root.resolve()), stare_images=str(args.stare_images.resolve()),
                          stare_masks=str(args.stare_masks.resolve()),
                          kaggle_parts=args.kaggle_parts,
                          round_selection=str(args.round_selection.resolve()) if args.round_selection else None)
            launch_path = run_dir/'launch.json'
            if launch_path.exists():
                previous = json.loads(launch_path.read_text(encoding='utf-8'))
                previous.setdefault('kaggle_parts', ['part_01', 'part_02', 'part_03'])
                if (execution_config(previous['config']) != execution_config(launch['config']) or
                        {k: v for k, v in previous.items() if k != 'config'} !=
                        {k: v for k, v in launch.items() if k != 'config'}):
                    raise ValueError('数据或训练参数发生变化，请为新实验指定 --run-dir')
            atomic_json(launch_path, launch)
            atomic_json(run_dir/'launch_config.json', public_config(cfg))
            update('running', 'prepare-data')
            message(f'训练预算 G0 {args.g0_steps} + 预热 {args.warmup_steps} + 桥 {args.bridge_steps}'
                    f' + 两轮学生 {args.student_steps}×2'
                    f' = {args.g0_steps+args.warmup_steps+args.bridge_steps+2*args.student_steps} 次更新')
            prepare(args, cfg)
            if args.prepare_only:
                update('prepared', 'prepare-data')
                atomic_json(run_dir/'progress.json', dict(state='prepared', phase='数据准备完成',
                    training_updates_done=0,
                    training_updates_total=args.g0_steps+args.warmup_steps+args.bridge_steps+2*args.student_steps))
                message('数据准备完成，可以使用相同启动命令开始训练。')
                return
            if not torch.cuda.is_available():
                raise RuntimeError('当前 Python 无法使用 CUDA')
            torch.cuda.set_device(torch.device(args.device))
            torch.set_num_threads(2)
            free, _ = torch.cuda.mem_get_info(torch.device(args.device))
            message(f'{args.experiment} 使用 {args.device}，可用显存 {free/1024**3:.2f} GiB')
            message('核验全部原图、掩膜和 FOV 文件')
            pipeline = Pipeline(cfg)
            plan = [('生成几何条件', (len(pipeline.paired), .4)),
                    ('训练 G0', (args.g0_steps, .8)), ('预热学生', (args.warmup_steps, .5)),
                    ('初始化教师', (1, 10)), ('训练桥网络', (args.bridge_steps, .7))]
            plan += [('评估预热学生', (1, 30))]
            for index in (1, 2):
                plan += [(f'合成第 {index} 轮', (len(pipeline.paired), 3.)),
                         (f'学生第 {index} 轮', (args.student_steps, 1.)),
                         (f'评估第 {index} 轮', (1, 30))]
            plan += [('导出结果', (1, 10))]
            training_budgets = {'训练 G0': args.g0_steps, '预热学生': args.warmup_steps,
                                '训练桥网络': args.bridge_steps,
                                '学生第 1 轮': args.student_steps, '学生第 2 轮': args.student_steps}
            phase_counts = {}
            def progress_update(info):
                phase_counts[info['phase']] = info['done']
                atomic_json(run_dir/'progress.json', dict(state='running', scope='全程',
                    training_updates_done=sum(phase_counts.get(name, 0) for name in training_budgets),
                    training_updates_total=sum(training_budgets.values()), **info))
            progress = Progress(plan, on_update=progress_update)
            pipeline.prepare(progress=progress.report('生成几何条件'))
            progress.finish('生成几何条件')
            def train(stage, name, index=1):
                update('running', stage, feedback_round=index)
                path = pipeline.round_dir(index)/'checkpoints'/pipeline.ckpt(stage).name
                advance = progress.report(name)
                first_report = True
                def report(done, total, **details):
                    nonlocal first_report
                    advance(done, total, reused=first_report, **details)
                    first_report = False
                pipeline.train(stage, resume=path.exists(), feedback_round=index,
                               progress=report)
                progress.finish(name)
            train('train-g0', '训练 G0')
            train('warmup-student', '预热学生')
            update('running', 'init-teacher')
            progress.report('初始化教师')
            pipeline.initialize_teacher(resume=pipeline.ckpt('init-teacher').exists())
            progress.finish('初始化教师')
            # Export the initialized student's target-domain result before feedback.
            update('running', 'evaluate-warmup')
            progress.report('评估预热学生')
            results = dict(warmup=evaluate_on_drive(pipeline, run_dir/'checkpoints/warmup_best.pt',
                                                   run_dir/'evaluation/warmup', 'warmup-student'))
            progress.finish('评估预热学生')
            atomic_json(run_dir/'result.json', results)
            train('train-bridge', '训练桥网络')
            for index in (1, 2):
                name = f'合成第 {index} 轮'
                update('running', 'synthesize', feedback_round=index)
                pipeline.synthesize(resume=True, feedback_round=index, progress=progress.report(name))
                progress.finish(name)
                train('train-student-teacher', f'学生第 {index} 轮', index)
                update('running', 'evaluation', feedback_round=index)
                progress.report(f'评估第 {index} 轮')
                results[f'round_{index}'] = evaluate_on_drive(pipeline,
                    pipeline.round_dir(index)/'checkpoints/student_best.pt',
                    run_dir/f'evaluation/round_{index}', 'train-student-teacher')
                progress.finish(f'评估第 {index} 轮')
                atomic_json(run_dir/'result.json', results)
            progress.report('导出结果')
            results['synthesis_comparison'] = synthesis_comparison(pipeline)
            atomic_json(run_dir/'result.json', results)
            update('complete', 'evaluation', result=str(run_dir/'result.json'))
            atomic_json(run_dir/'progress.json', dict(state='complete', phase='全部完成',
                training_updates_done=sum(training_budgets.values()),
                training_updates_total=sum(training_budgets.values()),
                time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
            progress.finish('导出结果')
            message(f'全部训练和评估完成，结果在 {run_dir / "result.json"}')
        except BaseException as error:
            update('failed', 'error', error=str(error))
            progress_path = run_dir/'progress.json'
            info = json.loads(progress_path.read_text(encoding='utf-8')) if progress_path.exists() else {}
            atomic_json(progress_path, dict(info, state='failed', error=str(error)))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=('drive_to_stare', 'stare_to_drive', 'round_joint', 'all_joint'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--kaggle-root', type=Path, default=PROJECT.parent/'kaggle(good)')
    parser.add_argument('--kaggle-parts', nargs='+',
                        choices=[f'part_{i:02d}' for i in range(1, 10)],
                        default=['part_01', 'part_02', 'part_03'])
    parser.add_argument('--kaggle-cache', type=Path, default=PROJECT/'runs/geobridge_ts/kaggle_feedback')
    parser.add_argument('--drive-root', type=Path, default=PROJECT.parent/'data/DRIVE')
    parser.add_argument('--stare-images', type=Path, default=PROJECT.parent/'data/STARE')
    parser.add_argument('--stare-masks', type=Path, default=PROJECT.parent/'data/labels-ah（stare的人工标注）')
    parser.add_argument('--round-selection', type=Path)
    parser.add_argument('--device', default='cuda:0')
    for key, default in [('g0-steps', 2871), ('warmup-steps', 900), ('bridge-steps', 2871),
                         ('student-steps', 1500), ('sampling-steps', 10), ('workers', 4)]:
        parser.add_argument('--'+key, type=positive, default=default)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--check-only', action='store_true', help='检查配对文件头、人工标注划分、预算和 GPU 后退出')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
