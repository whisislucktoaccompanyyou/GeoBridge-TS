#!/usr/bin/env python3
"""Compare strict 2-B with additional student training, sharing one fine-tuned G0."""
import argparse
import copy
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
from PIL import Image, ImageDraw
import torch

from configuration import execution_config, fingerprint, public_config, sha256
from data.fundus_manifest import atomic_json
from data.paired_pseudo import load_sample
from model.segmentation_core import InitialGenerator, SegmentationCore, freeze
from pseudo_labels.jobs import RunLock
from pseudo_labels.quality import save_png
from scripts.run_b_improvement import preflight, snapshot_source
from scripts.run_kaggle_feedback import Progress, message, positive
from training.checkpoints import (load_model, model_fingerprint, read_checkpoint,
                                  save_checkpoint)
from training.evaluation import evaluate, segmentation_metrics
from training.generator_validation import GeneratorValidator, save_canvas
from training.stages import Pipeline

LOCAL = ZoneInfo('Asia/Shanghai')
STRICT = '01_严格2B_固定分割模型'
FEEDBACK = '02_2B合成后继续训练学生'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def copy_file(source, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(source) != sha256(target):
            raise ValueError(f'已有导出文件与来源不一致: {target}')
        return
    temporary = target.with_name(target.name+'.tmp')
    shutil.copyfile(source, temporary)
    temporary.replace(target)


def export_synthetic(pipeline, model, output, common, progress=None):
    """Canvas-space structure proxies, with no ground-truth accuracy claim."""
    output, common = Path(output), Path(common)
    for folder in (output/'分割图', output/'逐图对照', output/'逐图记录', common):
        folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    model_hash = model_fingerprint(model)
    manifest = pipeline.run/'synthetic/manifest.jsonl'
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    metrics = []
    preview = Image.new('RGB', (3*200, min(16, len(rows))*224), '#182029')
    draw = ImageDraw.Draw(preview)
    for index, row in enumerate(rows, 1):
        sid = row['sample_id']
        record_path = output/'逐图记录'/(sid+'.json')
        synthesis_path = common/(sid+'.png')
        prediction_path = output/'分割图'/(sid+'.png')
        comparison_path = output/'逐图对照'/(sid+'.jpg')
        signature = fingerprint(dict(model=model_hash, image=row['image_sha256'],
            target=row['pseudo_sha256'], fov=sha256(row['fov_path']),
            canvas=pipeline.size, threshold=pipeline.cfg['evaluation']['threshold']))
        record = read_json(record_path) if record_path.is_file() else None
        reused = bool(record and record.get('signature') == signature and
                      all(p.is_file() for p in (synthesis_path, prediction_path, comparison_path)))
        if not reused or index <= 16:
            batch = load_sample(row, pipeline.size, pipeline.device())
            with torch.no_grad():
                probability = model.forward_probability(batch['image']).cpu().numpy().squeeze()
            mask = batch['mask'].cpu().numpy().squeeze() > .5
            valid = batch['valid'].cpu().numpy().squeeze() > .5
            values = segmentation_metrics(probability, mask, valid, pipeline.cfg['evaluation']['threshold'])
            pred = probability >= pipeline.cfg['evaluation']['threshold']
            synth = np.clip((batch['image'].cpu().numpy().squeeze()+1)*127.5, 0, 255).round().astype(np.uint8)
            tiles = [Image.fromarray(synth), Image.fromarray(mask.astype(np.uint8)*255),
                     Image.fromarray(pred.astype(np.uint8)*255)]
            if not reused:
                save_png(synthesis_path, synth)
                save_png(prediction_path, pred.astype(np.uint8)*255)
                panel = Image.new('RGB', (3*pipeline.size, pipeline.size+28), '#182029')
                panel_draw = ImageDraw.Draw(panel)
                for col, (title, tile) in enumerate(zip(('G0 synthesis', 'Input pseudo-label P', 'Predicted vessels'), tiles)):
                    panel.paste(tile, (col*pipeline.size, 28))
                    panel_draw.text((col*pipeline.size+5, 6), title, fill='white')
                label = 'undefined' if values['dice'] is None else f"{values['dice']:.2%}"
                panel_draw.text((2*pipeline.size+150, 6), 'Dice '+label, fill='white')
                panel.save(comparison_path, quality=90)
                record = dict(sample_id=sid, reference_sample_id=row['reference_sample_id'], seed=row['seed'],
                    signature=signature, model_fingerprint=model_hash, dice=values['dice'], cldice=values['cldice'],
                    precision=values['precision'], recall=values['recall'],
                    synthesis=str(synthesis_path.resolve()), prediction=str(prediction_path.resolve()),
                    comparison=str(comparison_path.resolve()), target=row['pseudo_mask_path'],
                    metric_scope='FOV at training canvas; pseudo-label structure proxy, not clinical ground truth')
                atomic_json(record_path, record)
            if index <= 16:
                top = (index-1)*224
                label = 'undefined' if record['dice'] is None else f"{record['dice']:.2%}"
                draw.text((5, top+4), f'{sid} | structure Dice {label}', fill='white')
                for col, tile in enumerate(tiles):
                    preview.paste(tile.resize((196, 196)), (col*200+2, top+24))
        metrics.append(record)
        if progress:
            progress(index, len(rows), reused=reused)
    preview.save(output/'合成与分割总览.jpg', quality=92)
    with (output/'合成图逐图Dice.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    defined = [r['dice'] for r in metrics if r['dice'] is not None]
    summary = dict(samples=len(metrics), defined_dice_samples=len(defined),
        structure_dice=float(np.mean(defined)) if defined else None,
        canvas=pipeline.size, threshold=pipeline.cfg['evaluation']['threshold'],
        model_fingerprint=model_hash, metric_scope=metrics[0]['metric_scope'])
    atomic_json(output/'合成指标汇总.json', summary)
    return summary


def source_student_path(source):
    return source/'round_02/checkpoints/student_best.pt'


def run(args):
    args.phase = 'g0'
    args.preflight_only = args.check_only
    old, cfg, diagnostic_plan = preflight(args)
    cfg['synthesis'].update(generator='g0', quality_approved=True)
    source = args.source_run.resolve()
    source_checkpoint = source_student_path(source)
    if not source_checkpoint.is_file():
        raise FileNotFoundError(source_checkpoint)
    source_report = read_json(source/'import_report.json')
    if not cfg.get('mock') and source_report.get('kaggle_images') != 8000:
        raise ValueError('本入口要求已完成的 8000 张来源实验')
    cfg['training']['student_steps'] = args.student_steps
    run_dir, report = args.run_dir.resolve(), args.results_dir.resolve()
    if run_dir == source or report == source or run_dir == report:
        raise ValueError('来源、运行目录和结果目录应分开')
    provenance = dict(source=str(source), source_g0_sha256=sha256(source/'checkpoints/g0_last.pt'),
        source_student_sha256=sha256(source_checkpoint), source_teacher_sha256=sha256(source/'checkpoints/teacher_init.pt'),
        results_dir=str(report), method='2-B G0-only; conditional D lr x0.25; shared G0; two student continuation rounds')
    if args.check_only:
        message(json.dumps(dict(source=str(source), output=str(run_dir), results=str(report),
            g0_additional_steps=args.g0_steps, student_additional_steps=args.student_steps*2,
            accepted=source_report['accepted_masks'], discriminator_lr=cfg['training']['discriminator_lr'],
            synthesis='G0 only, bridge/GPG disabled', device=args.device), ensure_ascii=False))
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    with RunLock(run_dir/'training.lock'):
        report.mkdir(parents=True, exist_ok=True)
        # Lock exports as well so two different runs cannot share a destination.
        with RunLock(report/'export.lock'):
            launch = run_dir/'comparison_launch.json'
            if launch.exists():
                previous = read_json(launch)
                if previous['provenance'] != provenance or execution_config(previous['config']) != execution_config(cfg):
                    raise ValueError('参数或来源发生变化，请使用新的运行和结果目录')
            else:
                if (report/'comparison_launch.json').exists():
                    raise ValueError('结果目录已经属于另一个运行')
                atomic_json(launch, dict(provenance=provenance, config=public_config(cfg)))
                copy_file(launch, report/'comparison_launch.json')
                snapshot_source(run_dir)
            atomic_json(run_dir/'launch_config.json', public_config(cfg))
            atomic_json(run_dir/'diagnostic_plan.json', diagnostic_plan)
            if (run_dir/'result.json').exists() and read_json(run_dir/'status.json').get('state') == 'complete':
                message(f'两种方法已经完成，结果在 {report}')
                return
            try:
                execute(args, old, cfg, diagnostic_plan, source_checkpoint, report)
            except BaseException as error:
                state = dict(state='failed', error=str(error), time=datetime.now(LOCAL).isoformat())
                atomic_json(run_dir/'status.json', state)
                atomic_json(report/'状态.json', state)
                raise


def execute(args, old, cfg, diagnostic_plan, source_checkpoint, report):
    run_dir = args.run_dir.resolve()
    torch.set_num_threads(2)
    n = sum(1 for line in Path(cfg['paths']['accepted_manifest']).open() if line.strip())
    phases = [('核验数据', (1, 240)), ('微调G0', (args.g0_steps, 1.6)),
              ('固定条件合成诊断', (1, 180)), ('生成2B合成图', (n, .5)),
              ('严格2B真实测试', (1, 10)), ('严格2B合成分割导出', (n, .3)),
              ('学生第1轮', (args.student_steps, 1.2)), ('评估第1轮', (1, 10)),
              ('合成第2轮', (n, .5)), ('学生第2轮', (args.student_steps, 1.2)),
              ('评估第2轮', (1, 10)), ('学生合成分割导出', (n, .3)), ('汇总结果', (1, 10))]
    def update(info):
        state = dict(state='running', run_dir=str(run_dir), results_dir=str(report), **info)
        atomic_json(run_dir/'progress.json', state)
        atomic_json(report/'进度.json', state)
        atomic_json(run_dir/'status.json', state)
    progress = Progress(phases, on_update=update)
    def task(name, action):
        advance = progress.report(name)
        result = action(advance)
        advance(progress.plan[name][0], progress.plan[name][0])
        progress.finish(name)
        return result
    pipeline = task('核验数据', lambda _: Pipeline(cfg))
    source_state = read_checkpoint(source_checkpoint, old, pipeline.data_version, 'train-student-teacher')
    initial = freeze(load_model(source_state, 'student', SegmentationCore(cfg).to(pipeline.device())))
    # Continue from the completed 8k student's selected weights, with new optimizers.
    init_path = pipeline.ckpt('init-teacher')
    if not init_path.is_file():
        save_checkpoint(init_path, 'init-teacher', 0, dict(student=initial, teacher=copy.deepcopy(initial)),
                        {}, {}, torch.amp.GradScaler('cpu', enabled=False), {}, cfg, pipeline.data_version,
                        dict(source_student=sha256(source_checkpoint)))
    else:
        read_checkpoint(init_path, cfg, pipeline.data_version, 'init-teacher',
                        dict(source_student=sha256(source_checkpoint)))
    fixed_state = read_checkpoint(args.source_run/'checkpoints/teacher_init.pt', old,
                                  pipeline.data_version, 'init-teacher')
    fixed = freeze(load_model(fixed_state, 'teacher', SegmentationCore(cfg).to(pipeline.device())))
    validator = GeneratorValidator(pipeline, diagnostic_plan, fixed, run_dir/'diagnostics', model_fingerprint(fixed))
    # Reuse expensive but identical geometry from the completed 8k run.
    for row in pipeline.paired:
        src = args.source_run/'geometry'/(row['sample_id']+'.npy')
        dest = run_dir/'geometry'/src.name
        if src.is_file() and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
    def train(stage, advance, round_index=1):
        path = pipeline.round_dir(round_index)/'checkpoints'/pipeline.ckpt(stage).name
        first = True
        def on_step(done, total, **details):
            nonlocal first
            advance(done, total, reused=first, **details)
            first = False
        pipeline.train(stage, resume=path.is_file(), feedback_round=round_index,
            init_from=args.source_run/'checkpoints/g0_last.pt' if stage == 'train-g0' else None,
            validate_generator=validator if stage == 'train-g0' else None, progress=on_step)
    task('微调G0', lambda advance: train('train-g0', advance))
    def diagnose(_):
        state, _ = pipeline.dependency('train-g0')
        g0 = freeze(load_model(state, 'g0', InitialGenerator(cfg).to(pipeline.device())))
        return validator.run(g0, None, 'selected_2b', full=True)
    diagnostic = task('固定条件合成诊断', diagnose)
    for name in ('comparison.jpg', 'summary.json', 'records.json'):
        copy_file(run_dir/'diagnostics/selected_2b'/name, report/'00_固定条件生成诊断'/name)
    copy_file(run_dir/'checkpoints/g0_selection.json', report/'G0候选选择.json')
    task('生成2B合成图', lambda advance: pipeline.synthesize(resume=True, progress=advance))
    test_rows = [r for r in pipeline.rows if r['split'] == 'test' and r.get('gt_mask_path')]
    def test(model, folder):
        return evaluate(model, test_rows, pipeline.size, pipeline.device(), cfg['evaluation']['threshold'], folder)
    strict_real = task('严格2B真实测试', lambda _: test(initial, report/STRICT/'真实测试集'))
    strict_proxy = task('严格2B合成分割导出', lambda advance: export_synthetic(pipeline, fixed,
        report/STRICT, report/'00_共用G0合成图', advance))
    del fixed, initial, source_state, fixed_state
    results = dict(strict_2b=dict(real_test=strict_real, synthetic_structure=strict_proxy,
        note='Only G0 changed; real-test student weights are the completed 8k baseline. Synthetic structure uses the fixed original teacher.'),
        g0_selection=read_json(run_dir/'checkpoints/g0_selection.json'), fixed_diagnostics=diagnostic)
    atomic_json(report/'result.json', results)
    for index in (1, 2):
        if index == 2:
            task('合成第2轮', lambda advance: pipeline.synthesize(resume=True, feedback_round=2, progress=advance))
        task(f'学生第{index}轮', lambda advance: train('train-student-teacher', advance, index))
        path = pipeline.round_dir(index)/'checkpoints/student_best.pt'
        state = read_checkpoint(path, cfg, pipeline.data_version, 'train-student-teacher')
        student = freeze(load_model(state, 'student', SegmentationCore(cfg).to(pipeline.device())))
        results[f'student_round_{index}'] = task(f'评估第{index}轮',
            lambda _: test(student, report/FEEDBACK/f'真实测试集_第{index}轮'))
        atomic_json(report/'result.json', results)
        del state
        if index == 1:
            del student
    results['student_synthetic_structure'] = task('学生合成分割导出', lambda advance:
        export_synthetic(pipeline, student, report/FEEDBACK, report/'00_共用G0合成图', advance))
    task('汇总结果', lambda _: finish_report(args, report, pipeline, results))
    done = dict(state='complete', results_dir=str(report), result=str(report/'result.json'),
                time=datetime.now(LOCAL).isoformat(), remaining_seconds=0)
    for path in (run_dir/'status.json', run_dir/'progress.json', report/'状态.json', report/'进度.json'):
        atomic_json(path, done)
    message(f'两种方法训练、分割、Dice 计算和合成图导出全部完成：{report}')


def finish_report(args, report, pipeline, results):
    strict = results['strict_2b']['real_test']['dice']
    r1, r2 = [results[f'student_round_{index}']['dice'] for index in (1, 2)]
    with (report/'真实测试集方法对比.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['method', 'samples', 'dice', 'dice_percent'])
        for name, value in [('strict_2b_unchanged_student', strict), ('student_round_1', r1), ('student_round_2', r2)]:
            writer.writerow([name, results['strict_2b']['real_test']['samples'], value, value*100])
    readme = f'''# 8k：严格 2-B 与合成后继续训练学生

来源实验：{args.source_run.resolve()}

两组共用同一个 G0：从已完成的 8k G0 导入权重，重置优化器追加 {args.g0_steps} 步，G0 学习率 1e-4、条件判别器学习率 2.5e-5，使用其他受试者参考。每 {args.validate_every} 步监控固定样本，按结构代理评分选择候选，不固定套用旧实验的第 1250 步。固定诊断受试者从本次 G0 更新中排除，历史权重曾见过这些图。生成仅使用 G0，桥网络和 GPG 均不参与。

## 两组的区别

- 严格 2-B：只微调 G0，固定原教师评估合成结构，不更新分割学生。真实测试结果沿用来源实验最终候选学生，Dice {strict:.2%}，用于对照，不能解释成 G0 微调带来的分割提升。
- 2-B 后继续训练学生：从来源实验最终候选学生权重开始，重置优化器，以新 G0 合成数据和真实标注/未标注数据进行 A/C/U 训练，每轮追加 {args.student_steps} 步，共两轮。第 1 轮真实测试 Dice {r1:.2%}，第 2 轮 {r2:.2%}。

真实测试集为原划分的 DRIVE 4 张和 STARE 4 张（DRIVE 从官方训练集留出，并非官方测试集），与来源实验完全相同。候选按验证集选择，测试集不参与参数更新或选权重。逐图全尺寸预测、五联图、metrics.csv、summary.json 在各组的“真实测试集”子目录。

## 图片和 Dice 的对应关系

- `00_共用G0合成图/`：全部 {len(pipeline.paired)} 个合格伪标签对应的 G0 合成图，按训练画布导出。
- 各组 `分割图/`、`逐图对照/`、`合成图逐图Dice.csv`：按相同样本 ID 对应合成图、输入 P 和预测。CSV 含合成图/预测/对照图路径与逐图 Dice。
- 各组 `合成与分割总览.jpg`：前 16 个样本的合成图、输入 P、分割预测及 Dice。
- `00_固定条件生成诊断/`：严格 2-B 同口径的固定教师、多参考、多种子诊断。

合成图 Dice 在 {pipeline.size}×{pipeline.size} 画布、FOV 内对比伪标签 P，只是结构代理；真实测试 Dice 在原图分辨率对比人工标注。二者不能混用。两组的合成分割模型不同，不能用各组的结构 Dice 高低来断言共用 G0 的质量发生变化。真实测试病例与 Kaggle 合成病例属于不同数据集，不存在逐病例的一一对应关系。

完整运行文件与可恢复检查点：{pipeline.run}
'''
    (report/'README.md').write_text(readme, encoding='utf-8')
    atomic_json(report/'result.json', results)
    atomic_json(pipeline.run/'result.json', results)
    from scripts.render_8k_2b_overview import render
    render(pipeline.run, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, default=PROJECT/'runs/geobridge_ts/joint_8k_20261214')
    parser.add_argument('--run-dir', type=Path, default=PROJECT/'runs/geobridge_ts/joint_8k_2b_compare_20261215')
    parser.add_argument('--results-dir', type=Path, default=PROJECT/'实验结果汇总/2026-12-15_8k_2B双方法对照')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--g0-steps', type=positive, default=1500)
    parser.add_argument('--student-steps', type=positive, default=4000)
    parser.add_argument('--bridge-steps', type=positive, default=3000)
    parser.add_argument('--warmup-steps', type=positive, default=900)
    parser.add_argument('--validate-every', type=positive, default=250)
    parser.add_argument('--checkpoint-every', type=positive, default=250)
    parser.add_argument('--gradient-diagnostics-every', type=int, default=250)
    parser.add_argument('--monitor-samples', type=positive, default=16)
    parser.add_argument('--diagnostic-samples', type=positive, default=16)
    parser.add_argument('--diagnostic-seeds', type=positive, default=3)
    parser.add_argument('--discriminator-lr-scale', type=float, default=.25)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.discriminator_lr_scale != .25:
        parser.error('严格 2-B 使用判别器学习率倍率 0.25')
    for key in ('source_run', 'run_dir', 'results_dir'):
        setattr(args, key, getattr(args, key).resolve())
    run(args)


if __name__ == '__main__':
    main()
