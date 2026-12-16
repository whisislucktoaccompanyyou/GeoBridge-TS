#!/usr/bin/env python3
"""Diagnose and fine-tune B, with a separate entry point for A/C/U feedback."""
import argparse
import copy
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import torch

from configuration import execution_config, public_config, sha256, validate_local, checkpoint_config
from data.fundus_manifest import atomic_json
from model.segmentation_core import InitialGenerator, SegmentationCore, freeze
from pseudo_labels.jobs import RunLock
from training.checkpoints import read_checkpoint, load_model, model_fingerprint
from training.generator_validation import GeneratorValidator, make_plan
from training.stages import Pipeline


def message(text):
    now = datetime.now(ZoneInfo('Asia/Shanghai'))
    print(f'[{now:%Y-%m-%d %H:%M:%S}] {text}', flush=True)


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]


def configure(args):
    source = args.source_run.resolve()
    old = json.loads((source/'launch_config.json').read_text(encoding='utf-8'))
    cfg = copy.deepcopy(old)
    cfg['paths']['run_dir'] = str(args.run_dir.resolve())
    cfg['training'].update(g0_steps=args.g0_steps, bridge_steps=args.bridge_steps,
        warmup_steps=args.warmup_steps, student_steps=args.student_steps, device=args.device,
        checkpoint_every=getattr(args, 'checkpoint_every', 250), validate_every=args.validate_every,
        conditional_discriminator=True, generator_reference_policy='different_training_subject',
        bridge_background_weight=.1, teacher_initialization='best',
        discriminator_lr=old['training']['discriminator_lr']*getattr(args, 'discriminator_lr_scale', 1.),
        keep_generator_checkpoints=True, generator_checkpoint_policy='proxy_best',
        gradient_diagnostics_every=getattr(args, 'gradient_diagnostics_every', 250))
    cfg['bridge'].update(sampling_steps=25, sampler='brownian')
    cfg['gpg'].update(times=[.4, .9], iterations=1, enabled=False)
    cfg['diagnostics'] = dict(sampling_steps=[25], samplers=['brownian'],
                             compare_gpg=getattr(args, 'compare_gpg', False),
                             monitor_samples=getattr(args, 'monitor_samples', 16))
    cfg['synthesis']['quality_approved'] = args.phase == 'feedback'
    original = read_rows(cfg['paths']['input_manifest'])
    paired = read_rows(cfg['paths']['accepted_manifest'])
    plan = make_plan(SimpleNamespace(cfg=cfg, paired=paired,
        unlabeled=[row for row in original if row['split'] == 'train' and not row.get('gt_mask_path')]),
        args.diagnostic_samples, args.diagnostic_seeds)
    cfg['training']['generator_holdout_subjects'] = plan['holdout_subjects']
    selected_path = getattr(args, 'g0_checkpoint', None)
    if selected_path is not None:
        selected_path = selected_path.resolve()
        selected = torch.load(selected_path, map_location='cpu', weights_only=False, mmap=True)
        if selected['stage'] != 'train-g0' or selected['config']['model'] != cfg['model'] or selected['config']['data'] != cfg['data']:
            raise ValueError('指定 G0 的阶段、模型结构或数据变换不匹配')
        selected_training = checkpoint_config(selected['config'], 'train-g0')['training']
        if selected_training['generator_holdout_subjects'] != plan['holdout_subjects']:
            raise ValueError('指定 G0 使用了其他监控样本划分')
        cfg['training'].update(selected_training, g0_checkpoint=str(selected_path))
    validate_local(cfg)
    return old, cfg, plan


def preflight(args):
    source = args.source_run.resolve()
    if args.run_dir.resolve() == source:
        raise ValueError('改进实验需要独立的 run-dir')
    old, cfg, plan = configure(args)
    if args.phase == 'bridge' and getattr(args, 'g0_checkpoint', None) is None:
        raise ValueError('bridge 阶段需要 --g0-checkpoint 指定已检查的 G0 权重')
    if args.phase in ('g0', 'g0-study', 'b') and getattr(args, 'g0_checkpoint', None) is not None:
        raise ValueError('--g0-checkpoint 用于 bridge 或 feedback 阶段')
    for filename in ('g0_last.pt', 'bridge_last.pt', 'teacher_init.pt'):
        path = source/'checkpoints'/filename
        if not path.is_file():
            raise FileNotFoundError(path)
    if not cfg['data'].get('unlabeled_only'):
        raise ValueError('本入口要求 Kaggle-only U 数据池')
    if cfg['model']['backend'] != 'legacy' and not cfg.get('mock', False):
        raise ValueError('正式训练要求 legacy 模型')
    if args.device.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('当前 Python 无法使用 CUDA')
        torch.cuda.get_device_properties(torch.device(args.device))
    if not (set(row['subject_id'] for row in read_rows(cfg['paths']['accepted_manifest']))-
            set(plan['holdout_subjects'])):
        raise ValueError('诊断样本过多，生成训练集为空')
    return old, cfg, plan


def run_study(args, status_path):
    variants = [('reference_d', args.discriminator_lr_scale),
                ('weaker_d', args.discriminator_lr_scale*args.weaker_discriminator_scale)]
    results = []
    for name, scale in variants:
        child = copy.copy(args)
        child.phase = 'g0'
        child.run_dir = args.run_dir/name
        child.discriminator_lr_scale = scale
        message(f'G0 短程对照 {name}，判别器学习率倍率 {scale}')
        run(child)
        selection_path = child.run_dir/'checkpoints/g0_selection.json'
        selection = json.loads(selection_path.read_text(encoding='utf-8'))
        config = json.loads((child.run_dir/'launch_config.json').read_text(encoding='utf-8'))
        curve = []
        for line in (child.run_dir/'training.jsonl').read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            validation = row.get('generator_validation')
            if validation is not None:
                curve.append(dict(step=row['step'], quality=validation.get('quality'),
                                  summary=validation['summary'], loss_gradients=row.get('loss_gradients')))
        results.append(dict(name=name, discriminator_lr=config['training']['discriminator_lr'],
                            g0_lr=config['training']['g0_lr'], selection=selection, curve=curve))
    summary = dict(variants=results, comparison='Only discriminator learning rate differs. Shared source, seeds and conditions.',
                   next_phase='bridge --g0-checkpoint <inspected snapshot>',
                   interpretation='Inspect comparison images before choosing a generator for bridge training.')
    atomic_json(args.run_dir/'study_summary.json', summary)
    atomic_json(status_path, dict(state='complete', phase='g0-study',
                                 summary=str(args.run_dir/'study_summary.json')))
    message(f'短程对照完成，请查看 {args.run_dir / "study_summary.json"}')


def snapshot_source(folder):
    destination = folder/'source_snapshot'
    files = [PROJECT/'configuration.py']
    for name in ('scripts', 'training', 'model', 'data'):
        files.extend((PROJECT/name).rglob('*.py'))
    hashes = {}
    for path in files:
        relative = path.relative_to(PROJECT)
        target = destination/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        hashes[str(relative)] = sha256(path)
    atomic_json(destination/'sha256.json', hashes)


def run(args):
    old, cfg, proposed_plan = preflight(args)
    if args.preflight_only:
        phase_budgets = {
            'diagnose': (), 'g0-study': ('g0_steps',), 'g0': ('g0_steps',),
            'bridge': ('warmup_steps', 'bridge_steps'),
            'b': ('g0_steps', 'warmup_steps', 'bridge_steps'), 'feedback': ('student_steps',),
        }
        print(json.dumps(dict(device=args.device, source=str(args.source_run.resolve()),
            output=str(args.run_dir.resolve()), phase=args.phase,
            training_steps={key: cfg['training'][key] for key in phase_budgets[args.phase]},
            diagnostic_samples=len(proposed_plan['cases']), weights_only_initialization=True,
            config=public_config(cfg)), ensure_ascii=False, indent=2))
        return
    folder = args.run_dir.resolve()
    with RunLock(folder/'training.lock'):
        status_path = folder/'status.json'
        previous_threads = torch.get_num_threads()
        try:
            execute(args, old, cfg, proposed_plan, status_path)
        except BaseException as error:
            atomic_json(status_path, dict(state='failed', error=str(error),
                                         time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
            raise
        finally:
            # CPU replay must use the same reduction order as uninterrupted runs.
            torch.set_num_threads(previous_threads)


def execute(args, old, cfg, proposed_plan, status_path):
    folder = args.run_dir.resolve()
    plan_path = folder/'diagnostic_plan.json'
    config_path = folder/'launch_config.json'
    launch_path = folder/'launch.json'
    provenance = dict(source=str(args.source_run.resolve()),
                      g0_sha256=sha256(args.source_run/'checkpoints/g0_last.pt'),
                      bridge_sha256=sha256(args.source_run/'checkpoints/bridge_last.pt'),
                      teacher_sha256=sha256(args.source_run/'checkpoints/teacher_init.pt'))
    if config_path.is_file():
        previous = json.loads(config_path.read_text(encoding='utf-8'))
        if execution_config(previous) != execution_config(cfg):
            raise ValueError('实验参数变化；请使用新运行目录。原目录支持增加 steps')
        if json.loads(launch_path.read_text(encoding='utf-8')) != provenance:
            raise ValueError('导入权重来源变化；请使用新运行目录')
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        if plan != proposed_plan:
            raise ValueError('固定诊断样本或随机种子变化；请使用新运行目录')
    else:
        plan = proposed_plan
        atomic_json(plan_path, plan)
        atomic_json(launch_path, provenance)
        snapshot_source(folder)
    atomic_json(config_path, public_config(cfg))
    atomic_json(status_path, dict(state='running', phase=args.phase))
    if args.phase == 'g0-study':
        run_study(args, status_path)
        return
    torch.set_num_threads(2)
    message('核验数据文件和检查点，准备独立改进实验')
    pipeline = Pipeline(cfg)
    device = pipeline.device()
    evaluator_state = read_checkpoint(args.source_run/'checkpoints/teacher_init.pt', old,
                                      pipeline.data_version, 'init-teacher')
    evaluator = freeze(load_model(evaluator_state, 'teacher', SegmentationCore(old).to(device)))
    validator = GeneratorValidator(pipeline, plan, evaluator, folder/'diagnostics', model_fingerprint(evaluator))
    # A previous source snapshot remains the provenance of its checkpoints.
    # Capture this invocation separately when resuming after source edits.
    invocation = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
    snapshot_source(folder/'invocations'/invocation)
    arguments = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    atomic_json(folder/'invocations'/f'{invocation}.json', dict(arguments=arguments, config=public_config(cfg)))

    if args.phase in ('diagnose', 'g0', 'b', 'bridge'):
        baseline = folder/'diagnostics/baseline/complete.json'
        if not baseline.is_file():
            message('导出现有 G0、桥和 GPG 的固定输入对照')
            state = read_checkpoint(args.source_run/'checkpoints/g0_last.pt', old, pipeline.data_version, 'train-g0')
            g0 = freeze(load_model(state, 'g0', InitialGenerator(old).to(device)))
            bridge = None
            if args.phase != 'g0':
                state = read_checkpoint(args.source_run/'checkpoints/bridge_last.pt', old, pipeline.data_version, 'train-bridge')
                bridge = freeze(load_model(state, 'bridge', pipeline.bridge_model().to(device)))
            validator.run(g0, bridge, 'baseline', full=True)
            atomic_json(baseline, dict(complete=True, provenance=provenance))
            del state, g0, bridge
        if args.phase == 'diagnose':
            atomic_json(status_path, dict(state='complete', phase='diagnose'))
            return

        def progress(name):
            def report(done, total, **details):
                if done == 0 or done == total or done % 100 == 0 or details.get('validation_dice') is not None:
                    message(f'{name} {done}/{total} {json.dumps(details, ensure_ascii=False)}')
            return report

        def train(stage, source=None):
            checkpoint = pipeline.ckpt(stage)
            message(f'开始 {stage}，每 {cfg["training"]["validate_every"]} 步验证')
            pipeline.train(stage, resume=checkpoint.is_file(), init_from=source,
                           validate_generator=validator, progress=progress(stage))

        if args.phase != 'bridge':
            train('train-g0', args.source_run/'checkpoints/g0_last.pt')
        if args.phase == 'g0':
            state, _ = pipeline.dependency('train-g0')
            g0 = freeze(load_model(state, 'g0', InitialGenerator(cfg).to(device)))
            validator.run(g0, None, f'final_g0_{cfg["training"]["g0_steps"]}', full=True)
            atomic_json(status_path, dict(state='complete', phase='g0',
                selection=str(folder/'checkpoints/g0_selection.json'), next_phase='inspect_then_bridge'))
            message(f'G0 短程训练完成，候选与中间权重在 {folder / "checkpoints"}')
            return
        train('warmup-student')
        pipeline.initialize_teacher(resume=pipeline.ckpt('init-teacher').is_file())
        teacher_state, _ = pipeline.dependency('init-teacher')
        validator.guidance_teacher = freeze(load_model(teacher_state, 'teacher', SegmentationCore(cfg).to(device)))
        train('train-bridge', args.source_run/'checkpoints/bridge_last.pt')
        message('导出微调后的多参考、多种子、采样步数及 GPG 对照')
        states, _ = pipeline.generation_dependencies()
        g0 = freeze(load_model(states['train-g0'], 'g0', InitialGenerator(cfg).to(device)))
        bridge = freeze(load_model(states['train-bridge'], 'bridge', pipeline.bridge_model().to(device)))
        validator.run(g0, bridge, f'final_g0_{cfg["training"]["g0_steps"]}_bridge_{cfg["training"]["bridge_steps"]}', full=True)
        atomic_json(status_path, dict(state='complete', phase=args.phase, next_phase='feedback',
                    selected_g0_step=states['train-g0']['step'], selected_bridge_step=states['train-bridge']['step'],
                    diagnostics=str(folder/'diagnostics'), note='Inspect synthesis appearance and vessel alignment.'))
        message(f'B 训练及诊断完成，输出在 {folder / "diagnostics"}')
        return

    message('使用当前 B 接入两轮 A/C/U，生成期间固定各轮教师')
    for feedback_round in (1, 2):
        pipeline.synthesize(resume=True, feedback_round=feedback_round)
        checkpoint = pipeline.round_dir(feedback_round)/'checkpoints/student_last.pt'
        pipeline.train('train-student-teacher', resume=checkpoint.is_file(), feedback_round=feedback_round)
    from scripts.run_kaggle_feedback import evaluate_on_drive, synthesis_comparison
    evaluation = folder/'evaluation'
    results = dict(warmup=evaluate_on_drive(pipeline, folder/'checkpoints/warmup_best.pt',
                    evaluation/'warmup', 'warmup-student'))
    for index in (1, 2):
        results[f'round_{index}'] = evaluate_on_drive(pipeline,
            pipeline.round_dir(index)/'checkpoints/student_best.pt', evaluation/f'round_{index}', 'train-student-teacher')
    results['synthesis_comparison'] = synthesis_comparison(pipeline)
    atomic_json(folder/'result.json', results)
    atomic_json(status_path, dict(state='complete', phase='feedback', result=str(folder/'result.json')))


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('需要正整数')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = PROJECT/'runs/geobridge_ts'
    parser.add_argument('--source-run', type=Path, default=root/'kaggle_feedback')
    parser.add_argument('--run-dir', type=Path, default=root/'kaggle_b_stability')
    parser.add_argument('--phase', choices=('diagnose', 'g0-study', 'g0', 'bridge', 'b', 'feedback'), default='g0-study')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--g0-steps', type=positive, default=1500, help='导入原始权重后的目标微调步数')
    parser.add_argument('--bridge-steps', type=positive, default=3000, help='导入旧权重后的目标微调步数')
    parser.add_argument('--warmup-steps', type=positive, default=900)
    parser.add_argument('--student-steps', type=positive, default=1500, help='每轮新增学生更新步数')
    parser.add_argument('--validate-every', type=positive, default=250)
    parser.add_argument('--checkpoint-every', type=positive, default=250)
    parser.add_argument('--gradient-diagnostics-every', type=int, default=250, help='梯度诊断间隔，0 关闭')
    parser.add_argument('--discriminator-lr-scale', type=float, default=1., help='单组 G0 训练的判别器学习率倍率')
    parser.add_argument('--weaker-discriminator-scale', type=float, default=.25, help='短程对照第二组的判别器学习率倍率')
    parser.add_argument('--g0-checkpoint', type=Path, help='bridge/feedback 使用的 G0 中间或候选权重')
    parser.add_argument('--compare-gpg', action='store_true', help='诊断额外导出 GPG 对照；基础采样关闭 GPG')
    parser.add_argument('--monitor-samples', type=positive, default=16)
    parser.add_argument('--diagnostic-samples', type=positive, default=16)
    parser.add_argument('--diagnostic-seeds', type=positive, default=3)
    parser.add_argument('--preflight-only', action='store_true', help='检查路径、配置和设备后退出')
    args = parser.parse_args()
    if (not 0 < args.weaker_discriminator_scale < 1 or args.discriminator_lr_scale <= 0 or
            not math.isfinite(args.discriminator_lr_scale)):
        parser.error('判别器学习率倍率需要为正，较弱对照倍率需要小于 1')
    args.source_run = args.source_run.resolve()
    args.run_dir = args.run_dir.resolve()
    run(args)


if __name__ == '__main__':
    main()
