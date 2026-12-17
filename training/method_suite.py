"""One stage loop shared by all supervised, pseudo-label and SSL experiments."""
from __future__ import annotations

import json
import os
import pickle
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from configuration import fingerprint, sha256
from data.fundus_manifest import atomic_json, write_manifest
from data.method_suite import validate_cross_domain_rows, validate_method_sources
from data.paired_pseudo import StatefulSampler
from data.suite_transforms import apply_style, channel_gamma, sample, structure_targets
from model.ema_teacher import make_teacher, update_ema
from model.method_suite import RGBUNet, build_method_model, primary_logits, transfer_encoder_weights
from training.checkpoints import (load_model, model_fingerprint, restore_rng, rng_state,
                                  seed_everything)
from training.losses import segmentation_loss
from training.suite_evaluation import test_student, validate
from training.suite_reports import save_curve, write_csv

DIRECTIONS = ('drive_to_stare', 'stare_to_drive')


@dataclass(frozen=True)
class Method:
    pool: str = 'manual'
    patch: bool = False
    gamma: bool = False
    pretrain: str = ''
    joint: str = ''
    control: str = 'manual_baseline'


METHODS = {
    'manual_baseline': Method(),
    'patch_unet': Method(patch=True),
    'patch_rsf': Method(patch=True, control='patch_unet'),
    'wnet_no_gamma': Method(),
    'wnet_gamma': Method(gamma=True, control='wnet_no_gamma'),
    'pseudo_pretrain': Method(pool='xp', pretrain='pseudo'),
    'ssl_pretrain': Method(pool='x', pretrain='denoise'),
    'dual_head_single': Method(pool='xp', joint='shared'),
    'dual_head': Method(pool='xp', joint='separate', control='dual_head_single'),
    'style_off': Method(),
    'style_kaggle': Method(pool='x', control='style_off'),
    'structure_off': Method(),
    'structure_aux': Method(pool='xp', joint='structure', control='structure_off'),
}


def save_state(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)


def model_options(cfg):
    return {key: cfg['model'][key] for key in ('base_channels', 'depth')}


def pool_version(pool):
    keys = ('sample_id', 'image_sha256', 'pseudo_sha256', 'fov_sha256', 'weight_sha256')
    return fingerprint([{key: row.get(key) for key in keys} for row in pool])


def e1_metadata(cfg, pool):
    return dict(architecture='RGBUNet', **model_options(cfg), input_channels=3,
                input_size=cfg['data']['full_image_size'], mock=cfg['mock'],
                source='kaggle_xp', pool_sha256=pool_version(pool))


def initialize_weights(model, cfg, method_id, pool):
    """Only import the declared student weights, never optimizer or progress."""
    if method_id.startswith('wnet_'):
        path = cfg['model']['wnet_pretrained_weights']
        if not path:
            print('警告：未配置 W-Net 预训练权重，明确使用随机初始化。', flush=True)
            return dict(status='wnet_random_no_weights', path=None)
    elif method_id == 'pseudo_pretrain' and cfg['model']['e1_weights']:
        path = cfg['model']['e1_weights']
    else:
        return dict(status='random', path=None)

    if not Path(path).is_file():
        raise FileNotFoundError(f'预训练权重不可用 {path}')
    try:
        state = torch.load(path, map_location='cpu', weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ValueError('外部权重只接受纯张量及可验证元数据，请勿导入旧训练状态') from exc
    if not isinstance(state, dict) or 'job_hash' in state:
        raise ValueError('不能将本套件的人工监督检查点当作跨域预训练权重')
    if method_id == 'pseudo_pretrain':
        expected = e1_metadata(cfg, pool)
        if state.get('metadata') != expected:
            raise ValueError(f'E1 结构、通道、尺寸或 Kaggle 数据指纹不兼容，要求 {expected}')
    weights = state.get('model', state.get('state_dict', state))
    model.load_state_dict(weights, strict=True)
    return dict(status='loaded', path=path, sha256=sha256(path), strict=True,
                fingerprint=model_fingerprint(model), metadata=state.get('metadata'))


def _on_device(tensor, device):
    return tensor.unsqueeze(0).to(device)


def mask_loss(logits, batch):
    weight = batch['valid'] * batch.get('confidence', 1.)
    return segmentation_loss(logits.sigmoid(), _on_device(batch['mask'], logits.device),
                             _on_device(weight, logits.device))


def manual_loss(model, batch, cfg, spec, device, rng, styles):
    x = batch['image']
    if spec.gamma:
        x = channel_gamma(x, rng, cfg['training']['gamma_range'])
    if styles:
        x = apply_style(x, batch['valid'], rng.choice(styles), cfg['training']['style_strength'])
    output = model(_on_device(x, device))
    loss = mask_loss(primary_logits(output), batch)
    if isinstance(output, dict) and 'stage1_logits' in output:
        loss = loss + .5 * mask_loss(output['stage1_logits'], batch)
    return loss


def auxiliary_loss(output, batch, kind, train):
    if kind in ('shared', 'separate'):
        key = 'pseudo_logits' if kind == 'separate' else 'human_logits'
        return train['pseudo_loss_weight'] * mask_loss(output[key], batch)
    if kind != 'structure':
        raise ValueError(f'未知辅助任务 {kind}')
    target, weight = structure_targets(batch['mask'], batch['valid'],
                                       train['structure_min_pixels'], train['structure_distance_radius'])
    pred = output['structure_logits'].sigmoid()
    target = _on_device(target, pred.device)
    weight = _on_device(weight * batch.get('confidence', 1.), pred.device)
    skeleton = segmentation_loss(pred[:, :1], target[:, :1], weight)
    distance = ((pred[:, 1:] - target[:, 1:]).abs() * weight).sum() / weight.sum().clamp_min(1)
    return train['structure_loss_weight'] * (skeleton + distance)


def _step_loss(model, phase, spec, cfg, device, step, samplers, source, pool, styles):
    # Independent streams keep the same geometric view of the same source image
    # across ablations regardless of how many Kaggle or appearance draws are made.
    seed = cfg['seed'] + 4 * step
    train = cfg['training']
    if phase == 'supervised':
        row = source[samplers['manual'].next()]
        batch = sample(row, cfg, random.Random(seed), label_key='gt_mask_path', patch=spec.patch)
        human = manual_loss(model, batch, cfg, spec, device, random.Random(seed+1), styles)
        if not spec.joint:
            return human
    row = pool[samplers['kaggle'].next()]
    if phase == 'denoise':
        clean = sample(row, cfg, random.Random(seed+2))['image']
        clean = _on_device(clean, device)
        noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(seed+3))
        corrupted = (clean + noise.to(device)*train['ssl_noise_std']).clamp(0, 1)
        return F.smooth_l1_loss(model(corrupted).sigmoid(), clean)

    batch = sample(row, cfg, random.Random(seed+3), label_key='pseudo_mask_path')
    output = model(_on_device(batch['image'], device))
    if phase == 'pseudo':
        return mask_loss(primary_logits(output), batch)
    return human + auxiliary_loss(output, batch, spec.joint, train)


def train_phase(model, phase, cfg, spec, device, folder, job_hash, *,
                source=(), validation=(), pool=(), styles=(), resume=False):
    """Only the supervised phase can validate or select a checkpoint."""
    supervised = phase == 'supervised'
    train = cfg['training']
    if supervised:
        epochs, per_epoch = train['epochs'], train['steps_per_epoch']
    else:
        key = 'pseudo_pretrain_epochs' if phase == 'pseudo' else 'self_supervised_epochs'
        epochs, per_epoch = train[key], len(pool)
    total = epochs * per_epoch
    if not total:
        raise ValueError(f'阶段 {phase} 数据或训练步数为空')
    track = supervised and train['ema_enabled'] and spec.pretrain != 'pseudo'
    teacher = make_teacher(model) if track else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=train['learning_rate'],
                                  weight_decay=train['weight_decay'])
    samplers = {}
    if supervised:
        samplers['manual'] = StatefulSampler(len(source), cfg['seed'])
    if not supervised or spec.joint:
        samplers['kaggle'] = StatefulSampler(len(pool), cfg['seed']+1)
    last = folder / (phase+'_last.pt')
    best_path = folder / 'best.pt'
    start, running, best, curve = 0, 0., None, []
    if resume and last.exists():
        state = torch.load(last, map_location='cpu', weights_only=False)
        if state['job_hash'] != job_hash or state['phase'] != phase:
            raise ValueError('恢复阶段或配置、数据指纹不符')
        load_model(state, 'student', model)
        if teacher is not None:
            load_model(state, 'teacher', teacher)
        optimizer.load_state_dict(state['optimizer'])
        for name, sampler in samplers.items():
            sampler.load_state_dict(state['samplers'][name])
        restore_rng(state['rng'], device)
        start, running, best, curve = (state[k] for k in ('step', 'running', 'best', 'curve'))
        del state

    # Separate telemetry from checkpoints: monitoring never needs to load weights.
    phase_started = time.time()
    last_progress = 0.
    def progress(step):
        nonlocal last_progress
        last_progress = time.time()
        atomic_json(folder.parent / f'progress_{phase}.json', dict(
            phase=phase, step=step, total=total, initial_step=start,
            started_at=phase_started, updated_at=last_progress,
            elapsed=last_progress-phase_started, pid=os.getpid(), device=str(device)))
    progress(start)
    model.train()
    for step in range(start+1, total+1):
        optimizer.zero_grad(set_to_none=True)
        loss = _step_loss(model, phase, spec, cfg, device, step, samplers, source, pool, styles)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'{phase} step {step} 损失非有限值')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if teacher is not None:
            update_ema(model, teacher, train['ema_decay'])
        running += loss.item()
        end_epoch = step % per_epoch == 0
        if end_epoch:
            score = None
            if supervised:
                score = validate(model, validation, cfg, device, spec.patch)
                model.train()
                if best is None or score > best:
                    best = score
                    save_state(best_path, dict(model=model.state_dict(), job_hash=job_hash,
                                               step=step, source_val_dice=score,
                                               fingerprint=model_fingerprint(model)))
            curve.append(dict(phase=phase, epoch=step//per_epoch, step=step,
                              loss=running/per_epoch, source_val_dice=score, best_dice=best))
            print(f"{cfg['method']} {cfg['direction']} {phase} {step}/{total} "
                  f"loss={running/per_epoch:.5f} val={score}", flush=True)
            running = 0.
        if end_epoch or step % train['checkpoint_every_steps'] == 0:
            models = {'student': model}
            if teacher is not None:
                models['teacher'] = teacher
            save_state(last, dict(job_hash=job_hash, phase=phase, step=step, best=best,
                                  curve=curve, running=running, rng=rng_state(device),
                                  models={k: m.state_dict() for k, m in models.items()},
                                  model_fingerprints={k: model_fingerprint(m) for k, m in models.items()},
                                  optimizer=optimizer.state_dict(),
                                  samplers={k: s.state_dict() for k, s in samplers.items()}))
            if end_epoch:
                write_csv(folder.parent / (phase+'_curve.csv'), curve)
        if end_epoch or step == total or time.time()-last_progress >= 10:
            progress(step)
    return curve, teacher


def _pretrain(model, cfg, spec, device, folder, job_hash, pool, resume, weights):
    if not spec.pretrain or weights['status'] == 'loaded':
        return []
    ssl = spec.pretrain == 'denoise'
    task = RGBUNet(out_channels=3, **model_options(cfg)).to(device) if ssl else model
    curve, _ = train_phase(task, spec.pretrain, cfg, spec, device, folder, job_hash,
                           pool=pool, resume=resume)
    export = folder / (spec.pretrain+'_pretrained.pt')
    if ssl:
        info = transfer_encoder_weights(task, model)
        save_state(export, dict(encoder=task.encoder_state_dict(), metadata=info))
        weights.update(task='RGB denoising reconstruction, Smooth L1', transfer=info,
                       encoder_fingerprint=model_fingerprint(model.encoder))
    else:
        save_state(export, dict(model=model.state_dict(), metadata=e1_metadata(cfg, pool)))
        weights.update(task='Kaggle X + P', transfer='full RGB U-Net')
    weights.update(pretrained=str(export), pretrained_sha256=sha256(export),
                   supervised_initialization=model_fingerprint(model))
    return curve


def run_one(cfg, rows, pool, styles, device, resume, environment):
    method_id, direction = cfg['method'], cfg['direction']
    spec = METHODS[method_id]
    validate_cross_domain_rows(rows, direction)
    source, validation, target = [[r for r in rows if r['split'] == split]
                                  for split in ('train', 'val', 'test')]
    validate_method_sources(source, validation, target, pool if spec.pool == 'xp' else [],
                            allow_pseudo=spec.pool == 'xp')
    if spec.pool != 'manual' and not pool:
        raise ValueError(f'{method_id} 缺少 Kaggle 数据')
    if bool(styles) != (method_id == 'style_kaggle'):
        raise ValueError('风格库与实验配置不一致')
    root = Path(cfg['paths']['output_dir']) / method_id / direction / f"seed_{cfg['seed']}"
    folder = root / 'checkpoints'
    folder.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg['seed'])
    model = build_method_model(method_id, **model_options(cfg))
    enabled = cfg['training']['ema_enabled']
    ema_at = 'after_finetune' if spec.pretrain == 'pseudo' else 'before_supervised'
    if not enabled:
        ema_at = 'disabled'
    weights = initialize_weights(model, cfg, method_id, pool)
    compare_id = fingerprint(dict(rows=rows, mock=cfg['mock'], data=cfg['data'],
                                  model=model_options(cfg), training=cfg['training']))
    config = dict(cfg, method_spec=asdict(spec), threshold=.5, evaluated_model='student',
                  ema_initialization=ema_at, comparison_id=compare_id, weights=dict(weights),
                  architecture=type(model).__name__, input_channels=3,
                  input_size=cfg['data']['patch_size' if spec.patch else 'full_image_size'],
                  kaggle_samples=len(pool), pool_sha256=pool_version(pool),
                  style_sha256=fingerprint(styles) if styles else None)
    if method_id == 'patch_rsf':
        config['rsf'] = dict(basis='real Fourier', orientations='D4', dilations=[1, 2],
                             pooling='orientation max then scale mean')
    matched_input = None
    if method_id.startswith('wnet_'):
        matched_input = weights.get('sha256', 'random')
    elif method_id.startswith('dual_head'):
        matched_input = config['pool_sha256']
    job_hash = fingerprint(config)
    config_path = root / 'config.json'
    if config_path.exists():
        if not resume:
            raise FileExistsError(f'{root} 已存在，请用 --resume 或新输出目录')
        if fingerprint(json.loads(config_path.read_text(encoding='utf-8'))) != job_hash:
            raise ValueError(f'{root} 配置、权重或数据指纹已改变，禁止恢复')
    atomic_json(config_path, config)
    summary_path = root / 'test' / 'summary.json'
    if resume and summary_path.is_file():
        previous = json.loads(summary_path.read_text(encoding='utf-8'))
        if previous['test_label_hashes'] != {r['sample_id']: sha256(r['gt_mask_path']) for r in target}:
            raise ValueError(f'{root} 已完成测试的标注发生变化，不能复用历史指标')
        print(f'已完成，跳过 {root}', flush=True)
        return
    atomic_json(root / 'environment.json', dict(environment, device=str(device)))
    write_manifest(root / 'cross_domain_manifest.jsonl', rows)
    if pool:
        write_manifest(root / 'kaggle.jsonl', pool)
    if styles:
        atomic_json(root / 'style.json', dict(source='Kaggle X RGB mean/std', seed=cfg['seed'],
                    strength=cfg['training']['style_strength'], geometry_changed=False,
                    library=styles))
    model.to(device)
    weights.update(initial_fingerprint=model_fingerprint(model))
    if spec.pretrain and weights['status'] != 'loaded':
        weights.update(task='RGB denoising reconstruction, Smooth L1' if spec.pretrain == 'denoise'
                       else 'Kaggle X + P', stage=spec.pretrain)
    atomic_json(root / 'weights.json', weights)
    curve = _pretrain(model, cfg, spec, device, folder, job_hash, pool, resume, weights)
    atomic_json(root / 'weights.json', weights)
    # A pretraining-only pool is deliberately absent from manual fine-tuning.
    supervised, teacher = train_phase(model, 'supervised', cfg, spec, device, folder, job_hash,
                                     source=source, validation=validation, styles=styles,
                                     pool=pool if spec.joint else (), resume=resume)
    if ema_at == 'after_finetune':
        teacher = make_teacher(model)
    save_curve(root, curve + supervised)
    save_state(folder / 'final.pt', dict(model=model.state_dict(), job_hash=job_hash,
               teacher=teacher.state_dict() if teacher is not None else None,
               ema_initialization=ema_at, ema_steps=supervised[-1]['step'] if ema_at == 'before_supervised' else 0,
               step=supervised[-1]['step']))
    del teacher
    selected = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(selected['model'], strict=True)
    if selected['job_hash'] != job_hash or selected['fingerprint'] != model_fingerprint(model):
        raise ValueError('最佳检查点与当前实验不一致')
    result = test_student(model, target, cfg, device, spec.patch, root / 'test')
    dice = result['equal_image_mean']['dice']
    atomic_json(summary_path, dict(result, method=method_id, direction=direction, seed=cfg['seed'],
                mock=cfg['mock'], comparison_id=compare_id, control=spec.control, matched_input=matched_input,
                student_step=selected['step'], source_val_dice=selected['source_val_dice'],
                test_label_hashes={r['sample_id']: sha256(r['gt_mask_path']) for r in target},
                dice_over_070=dice > .70 if dice is not None else None))
    print(f"完成 {root}", flush=True)
