#!/usr/bin/env python3
"""Run the local Kaggle/DRIVE experiment with one EMA teacher refresh."""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import torch
from PIL import Image, ImageDraw, ImageOps

from configuration import config_version, load_config, public_config, validate_local
from data.fundus_manifest import atomic_json
from data.local_fundus import kaggle_images, prepare_local_data
from model.segmentation_core import SegmentationCore
from pseudo_labels.jobs import RunLock
from training.checkpoints import load_model, read_checkpoint
from training.evaluation import evaluate
from training.stages import Pipeline


LOCAL_TIME = ZoneInfo('Asia/Shanghai')


def message(text):
    print(f'[{datetime.now(LOCAL_TIME):%Y-%m-%d %H:%M:%S}] {text}', flush=True)


def duration(seconds):
    minutes = max(0, round(seconds/60))
    hours, minutes = divmod(minutes, 60)
    return f'{hours}h{minutes:02}m' if hours else f'{minutes}m'


class Progress:
    def __init__(self, plan, scope='全程', on_update=None):
        self.plan = dict(plan)
        self.scope = scope
        self.rates = {}
        self.completed = set()
        self.on_update = on_update

    def report(self, name):
        start = time.monotonic()
        last_print, measured, last_done, last_tick, measured_seconds = start, 0, None, start, 0.
        message(f'开始 {name}')

        def advance(done, total, *, reused=False, peak_memory_bytes=0, validation_dice=None):
            nonlocal last_print, measured, last_done, last_tick, measured_seconds
            tick = time.monotonic()
            if last_done is not None and not reused:
                measured += max(0, done-last_done)
                measured_seconds += tick-last_tick
            last_done = done
            last_tick = tick
            if done not in (0, 1, total) and tick-last_print < 20 and validation_dice is None:
                return
            current_estimate = self.plan[name][1]
            rate = measured_seconds/measured if measured >= 5 else current_estimate
            if measured >= 5:
                self.rates[name] = rate
            last_print = tick
            remaining = (total-done)*rate
            pending = self.plan.keys()-self.completed-{name}
            total_remaining = remaining
            for phase in pending:
                count, initial_rate = self.plan[phase]
                family = phase.split('第', 1)[0]
                measured_rate = next((value for label, value in self.rates.items()
                                      if label.split('第', 1)[0] == family), initial_rate)
                total_remaining += count*self.rates.get(phase, measured_rate)
            finish = datetime.now(LOCAL_TIME)+timedelta(seconds=total_remaining)
            if self.on_update:
                self.on_update(dict(phase=name, done=done, total=total,
                    percent=round(100*done/max(total, 1), 2),
                    remaining_seconds=round(total_remaining), estimated_finish=finish.isoformat(),
                    time=datetime.now(LOCAL_TIME).isoformat()))
            detail = f'，显存峰值 {peak_memory_bytes/1024**3:.2f} GiB' if peak_memory_bytes else ''
            if validation_dice is not None:
                detail += f'，验证 Dice {validation_dice:.4f}'
            message(f'{name} {done}/{total}（{done/max(total, 1):.1%}），本阶段约剩 {duration(remaining)}，'
                    f'{self.scope}预计 {finish:%m-%d %H:%M} 结束（随实测更新）{detail}')

        advance(0, self.plan[name][0])
        return advance

    def finish(self, name):
        self.completed.add(name)
        message(f'完成 {name}')


def config_for(args):
    c = load_config(PROJECT/'config/geobridge_ts.example.toml')
    run = args.run_dir.resolve()
    c['paths'].update(data_root=str(PROJECT.parent), input_manifest=str(run/'input.jsonl'),
                      accepted_manifest=str(run/'accepted.jsonl'), run_dir=str(run))
    c['data'].update(image_size=256, unlabeled_only=True)
    c['model']['attention_resolutions'] = [16]
    c['training'].update(g0_steps=args.g0_steps, warmup_steps=args.warmup_steps,
                         bridge_steps=args.bridge_steps, student_steps=args.student_steps,
                         checkpoint_every=250, validate_every=250, u_ramp_steps=1500,
                         device='cuda:0')
    c['bridge']['sampling_steps'] = args.sampling_steps
    c['gpg']['iterations'] = 1
    # This command runs unattended. It imports masks with QC and evaluates
    # each round. Visual inspection of the resulting comparison remains possible.
    c['synthesis']['quality_approved'] = True
    validate_local(c)
    return c


def evaluate_on_drive(pipeline, path, folder, stage):
    state = read_checkpoint(path, pipeline.cfg, pipeline.data_version, stage)
    device = pipeline.device()
    student = load_model(state, 'student', SegmentationCore(pipeline.cfg).to(device))
    rows = [r for r in pipeline.rows if r['split'] == 'test' and r.get('gt_mask_path')]
    return evaluate(student, rows, pipeline.size, device, pipeline.cfg['evaluation']['threshold'], folder)


def synthesis_comparison(pipeline):
    width, height = 280, 200
    stride = width+8
    row_height = height+28
    picks = min(6, len(pipeline.paired))
    canvas = Image.new('RGB', (4*stride, picks*row_height+28), '#171d24')
    draw = ImageDraw.Draw(canvas)
    for i, title in enumerate(('Real source', 'Vessel mask P', 'Round 1', 'Round 2')):
        draw.text((i*stride+8, 9), title, fill='white')
    for i in range(picks):
        row = pipeline.paired[i*(len(pipeline.paired)-1)//max(1, picks-1)]
        sid = row['sample_id']
        paths = [Path(row['image_path']), Path(row['pseudo_mask_path'])]
        paths.extend(pipeline.round_dir(k)/'synthetic'/f'{sid}.png' for k in (1, 2))
        top = 28+i*row_height
        draw.text((8, top+4), sid, fill='white')
        for j, path in enumerate(paths):
            with Image.open(path) as im:
                thumb = ImageOps.contain(ImageOps.exif_transpose(im).convert('RGB'), (width, height),
                                         Image.Resampling.LANCZOS)
            canvas.paste(thumb, (j*stride+4+(width-thumb.width)//2, top+24+(height-thumb.height)//2))
    dest = pipeline.run/'synthesis_comparison.jpg'
    canvas.save(dest, quality=92)
    return str(dest)


def run(args):
    c = config_for(args)
    folder = Path(c['paths']['run_dir'])
    inputs = kaggle_images(args.kaggle_root.resolve())
    paired = sum(path.is_file() for _, path in inputs)
    if not paired:
        raise ValueError('所选批次没有找到以 _vessel_mask.png 结尾的配对掩膜')
    plan = [('导入数据和生成 FOV', (len(inputs), .25))]
    if not args.prepare_only:
        plan += [('生成几何条件', (paired, .2)), ('训练 G0', (args.g0_steps, .32)),
                 ('预热学生', (args.warmup_steps, .22)), ('初始化教师', (1, 15)),
                 ('训练桥网络', (args.bridge_steps, .32)),
                 ('合成第 1 轮', (paired, 2.)),
                 ('学生第 1 轮', (args.student_steps, .45)),
                 ('合成第 2 轮', (paired, 2.)),
                 ('学生第 2 轮', (args.student_steps, .45)), ('评估及导出对照图', (1, 60))]
    progress = Progress(plan)
    with RunLock(folder/'training.lock'):
        launch_file = folder/'launch.json'
        launch = dict(config_version=config_version(c), kaggle_root=str(args.kaggle_root.resolve()),
                      drive_root=str(args.drive_root.resolve()))
        if launch_file.exists():
            if launch != json.loads(launch_file.read_text(encoding='utf-8')):
                raise ValueError('本运行目录已使用其他数据位置或参数。请为新实验指定 --run-dir')
        else:
            atomic_json(launch_file, launch)
            atomic_json(folder/'launch_config.json', public_config(c))
        if not args.prepare_only:
            if not torch.cuda.is_available():
                raise RuntimeError('当前 Python 进程没有可见 CUDA 设备')
            free, _ = torch.cuda.mem_get_info()
            message(f'使用 {torch.cuda.get_device_name()}，启动时显存可用 {free/1024**3:.2f} GiB')
            torch.set_num_threads(2)
        name = '导入数据和生成 FOV'
        info = prepare_local_data(c, inputs, args.drive_root.resolve(), args.workers, progress.report(name))
        message(f"导入统计 {json.dumps(info, ensure_ascii=False)}")
        progress.finish(name)
        if args.prepare_only:
            return
        # Dependency files are hashed and validated once per invocation.
        message('核验清单与文件哈希')
        pipeline = Pipeline(c)
        name = '生成几何条件'
        pipeline.prepare(progress=progress.report(name))
        progress.finish(name)

        def train(stage, name, feedback_round=1):
            checkpoint = pipeline.round_dir(feedback_round)/'checkpoints'/pipeline.ckpt(stage).name
            pipeline.train(stage, resume=checkpoint.exists(), feedback_round=feedback_round,
                           progress=progress.report(name))
            progress.finish(name)

        train('train-g0', '训练 G0')
        train('warmup-student', '预热学生')
        name = '初始化教师'
        progress.report(name)
        pipeline.initialize_teacher(resume=pipeline.ckpt('init-teacher').exists())
        progress.finish(name)
        train('train-bridge', '训练桥网络')
        for feedback_round in (1, 2):
            name = f'合成第 {feedback_round} 轮'
            pipeline.synthesize(resume=True, feedback_round=feedback_round, progress=progress.report(name))
            progress.finish(name)
            train('train-student-teacher', f'学生第 {feedback_round} 轮', feedback_round)

        name = '评估及导出对照图'
        progress.report(name)
        evaluation = folder/'evaluation'
        result = {'warmup': evaluate_on_drive(pipeline, pipeline.ckpt('warmup-student'),
                                             evaluation/'warmup', 'warmup-student')}
        for index in (1, 2):
            checkpoint = pipeline.round_dir(index)/'checkpoints/student_best.pt'
            result[f'round_{index}'] = evaluate_on_drive(pipeline, checkpoint,
                                                         evaluation/f'round_{index}', 'train-student-teacher')
        result['synthesis_comparison'] = synthesis_comparison(pipeline)
        atomic_json(folder/'result.json', result)
        progress.finish(name)
        message(f'全部完成。结果在 {folder / "result.json"}')


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('请指定正整数')
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=PROJECT/'runs/geobridge_ts/kaggle_feedback')
    parser.add_argument('--kaggle-root', type=Path, default=PROJECT.parent/'kaggle(good)')
    parser.add_argument('--drive-root', type=Path, default=PROJECT.parent/'data/DRIVE/training')
    parser.add_argument('--g0-steps', type=positive, default=2871)
    parser.add_argument('--warmup-steps', type=positive, default=900)
    parser.add_argument('--bridge-steps', type=positive, default=2871)
    parser.add_argument('--student-steps', type=positive, default=1500, help='每轮的训练步数')
    parser.add_argument('--sampling-steps', type=positive, default=10, help='每张合成图的桥采样步数')
    parser.add_argument('--workers', type=positive, default=6, help='导入和 FOV 预处理线程数')
    parser.add_argument('--prepare-only', action='store_true', help='只导入数据并生成 FOV')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
