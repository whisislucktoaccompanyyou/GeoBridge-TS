#!/usr/bin/env python3
"""Fixed-cache S0/S1/S2 ablation, with reproducible sampling and resumable states."""
import argparse
import copy
import csv
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
from PIL import Image
import torch

from configuration import fingerprint, public_config, sha256, validate_local, generation_config, scientific_config
from data.fundus_manifest import atomic_json, merge_manifests, validate_splits, PATH_FIELDS
from data.paired_pseudo import StatefulSampler, load_sample, appearance, restore_probability
from data.synthetic_pairs import read_synthetic_pairs
from model.segmentation_core import SegmentationCore
from model.ema_teacher import make_teacher, update_ema, uncertainty_target
from pseudo_labels.jobs import RunLock
from training.checkpoints import (seed_everything, read_checkpoint, load_model, save_checkpoint,
                                  restore_training, rng_state, restore_rng)
from training.evaluation import segmentation_metrics
from training.losses import segmentation_loss, masked_bce

LOCAL = ZoneInfo('Asia/Shanghai')
GROUPS = (('S0', 0., 0.), ('S1', .5, 0.), ('S2', .5, .1))
SOURCES = ('scripts/run_student_ablation.py', 'scripts/start_student_ablation.sh',
           'configuration.py', 'data/fundus_manifest.py', 'data/synthetic_pairs.py',
           'data/paired_pseudo.py', 'data/geometry.py', 'model/ema_teacher.py',
           'model/segmentation_core.py', 'training/checkpoints.py', 'training/evaluation.py',
           'training/losses.py') + tuple(str(p.relative_to(PROJECT))
                                       for p in sorted((PROJECT/'model/legacy').rglob('*.py')))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def message(value):
    print(f'[{datetime.now(LOCAL):%Y-%m-%d %H:%M:%S}] {value}', flush=True)


def duration(seconds):
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    return f'{hours}小时{rest//60:02d}分{rest%60:02d}秒'


class Reporter:
    def __init__(self, folder, steps, initial_rate=1.):
        self.folder, self.steps = Path(folder), steps
        self.started = time.monotonic()
        self.rates = dict(S0=.4*initial_rate, S1=.7*initial_rate, S2=initial_rate)
        self.measured = set()
        self.validation_seconds = 5.
        self.checkpoint_seconds = 2.
        self.done = dict.fromkeys(self.rates, 0)
        self.extra = {}
        self.active_group, self.active_step = None, None

    def update(self, phase, *, group=None, step=None, state='running', announce=True, **details):
        if group is None and state == 'failed':
            group, step = self.active_group, self.active_step
        if group is not None and step is not None:
            self.done[group] = step
            self.active_group, self.active_step = group, step
        total = 3*self.steps
        done = sum(self.done.values())
        remaining = sum((self.steps-self.done[g])*self.rates[g] for g in self.rates)
        # Include future validation/checkpoint overhead, plus final report.
        remaining += sum(math.ceil((self.steps-self.done[g])/self.extra.get('validate_every', 250))
                         for g in self.rates)*(self.validation_seconds+self.checkpoint_seconds) + 10
        if state == 'complete':
            remaining = 0
        now = datetime.now(LOCAL)
        self.extra.update(details)
        info = dict(state=state, phase=phase, group=group, step=step, group_steps=self.steps,
                    done=done, total=total, percent=round(100*done/total, 2),
                    elapsed_seconds=time.monotonic()-self.started,
                    remaining_seconds=remaining, estimated_finish=(now+timedelta(seconds=remaining)).isoformat(),
                    time=now.isoformat(), pid=os.getpid(), seconds_per_step=self.rates,
                    measured_groups=sorted(self.measured), **self.extra)
        atomic_json(self.folder/'status.json', info)
        if announce:
            position = f'{group} {step}/{self.steps}步；' if group is not None else ''
            message(f'{phase}；{position}总进度 {done}/{total} ({info["percent"]:.1f}%)；'
                    f'已用 {duration(info["elapsed_seconds"])}；预计剩余 {duration(remaining)}；'
                    f'预计结束 {now+timedelta(seconds=remaining):%m-%d %H:%M:%S} 北京时间'
                    + ('（准备阶段耗时另计；训练速度尚待实测）' if not self.measured else '（随实测速率更新）'))
        return info


def configure(args):
    source, cache_run, output = args.source_run.resolve(), args.cache_run.resolve(), args.run_dir.resolve()
    if output in (source, cache_run) or any(p in output.parents for p in (source, cache_run)):
        raise ValueError('新实验目录必须独立于来源运行和缓存运行')
    cfg = read_json(source/'launch_config.json')
    cache_cfg = read_json(cache_run/'launch_config.json')
    for key in ('model', 'data'):
        if cfg[key] != cache_cfg[key]:
            raise ValueError(f'预热与合成缓存的{key}不一致')
    if cfg.get('mock', False) != cache_cfg.get('mock', False):
        raise ValueError('模拟和正式来源不能混用')
    if cache_cfg['synthesis'].get('generator') != 'g0' or cache_cfg['gpg'].get('enabled', True):
        raise ValueError('要求 G0-only 且关闭 GPG 的已有缓存')
    selected = read_json(cache_run/'checkpoints/g0_selection.json')
    selected_path = cache_run/'checkpoints'/Path(selected['checkpoint']).name
    required = [source/'checkpoints/warmup_best.pt', cache_run/'synthetic/manifest.jsonl', selected_path,
                source/'prepared.json', cache_run/'prepared.json',
                Path(cfg['paths']['input_manifest']), Path(cfg['paths']['accepted_manifest'])]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    if not cfg.get('mock'):
        if selected['step'] != 250 or cfg['data']['image_size'] != 256 or not cfg['data'].get('unlabeled_only'):
            raise ValueError('正式对照要求8K第250步候选、256画布和独立U数据池')
        if read_json(source/'import_report.json')['kaggle_images'] != 8000:
            raise ValueError('正式对照要求8K来源')
    version = read_json(source/'prepared.json')['data_version']
    if read_json(cache_run/'prepared.json')['data_version'] != version:
        raise ValueError('来源预热和合成缓存的数据版本不一致')
    warmup = read_checkpoint(required[0], cfg, version, 'warmup-student')
    warmup_hash = sha256(required[0])
    cache_hash = sha256(required[1])
    # Verify selected G0 against the actual generation metadata, without loading G0 to GPU.
    first = json.loads(required[1].open().readline())
    metadata = read_json(first['generation_metadata'])
    if metadata['dependencies']['train-g0'] != sha256(selected_path):
        raise ValueError('缓存不是所选G0生成的版本')
    if metadata['config']['synthesis'].get('generator') != 'g0' or metadata.get('gpg'):
        raise ValueError('缓存元数据含桥/GPG或不是G0输出')
    expected_version = fingerprint(dict(dependencies=metadata['dependencies'], data=version,
                                        config=generation_config(metadata['config'])))
    legacy_version = fingerprint(dict(dependencies=metadata['dependencies'], data=version,
                                      config=scientific_config(metadata['config'])))
    if first['generation_version'] not in (expected_version, legacy_version):
        raise ValueError('生成版本与数据/来源配置不一致')
    cfg['paths']['run_dir'] = str(output)
    cfg['training'].update(device=args.device, student_steps=args.steps, validate_every=args.validate_every,
                           checkpoint_every=args.validate_every, lambda_a=1., lambda_c=.5, lambda_u=.1)
    cfg['synthesis'].update(generator='g0', quality_approved=True)
    cfg['gpg']['enabled'] = False
    validate_local(cfg)
    launch = dict(format_version=1, source=str(source), cache_run=str(cache_run), config=public_config(cfg),
                  warmup_sha256=warmup_hash, cache_manifest_sha256=cache_hash, data_version=version,
                  selected_g0_step=selected['step'], selected_g0_sha256=metadata['dependencies']['train-g0'],
                  implementation={name: sha256(PROJECT/name) for name in SOURCES},
                  sampling='independent A/C/U samplers; flip seed=(seed, branch, step); U RNG isolated',
                  selection='validation equal-image Dice; include step 0; no test-set evaluation',
                  groups=[dict(name=g, a=1., c=c, u=u) for g, c, u in GROUPS])
    return cfg, launch, warmup, first['generation_version']


def prepare_data(cfg, launch, cache_version, reporter):
    original = read_rows(cfg['paths']['input_manifest'])
    rows = merge_manifests(original, read_rows(cfg['paths']['accepted_manifest']))
    validate_splits(rows)
    versions = []
    for index, row in enumerate(rows, 1):
        files = {key: sha256(row[key]) for key in PATH_FIELDS if row.get(key)}
        if files['image_path'] != row['image_sha256'] or (row.get('pseudo_sha256') and
                files['pseudo_mask_path'] != row['pseudo_sha256']):
            raise ValueError('原图或伪标签发生变化: '+row['sample_id'])
        versions.append(dict(row=row, files=files))
        if index % 100 == 0 or index == len(rows):
            reporter.update(f'核对原图及标签 {index}/{len(rows)}')
    if fingerprint(versions) != launch['data_version']:
        raise ValueError('实际数据与预热权重的数据指纹不一致')
    paired = [r for r in rows if r['split'] == 'train' and r.get('pseudo_status') == 'accepted']
    def progress(done, total):
        if done % 100 == 0 or done == total:
            reporter.update(f'核对已有合成缓存 {done}/{total}')
    synthetic = read_synthetic_pairs(Path(launch['cache_run'])/'synthetic/manifest.jsonl', paired,
                                     cache_version, cfg['data']['allow_mock'], progress)
    pools = dict(labeled=[r for r in rows if r['split'] == 'train' and r.get('gt_mask_path')],
                 synthetic=synthetic,
                 unlabeled=[r for r in original if r['split'] == 'train' and not r.get('gt_mask_path')])
    validation = [r for r in rows if r['split'] == 'val' and r.get('gt_mask_path')]
    if not validation or any(not pool for pool in pools.values()):
        raise ValueError('A/C/U或验证数据池为空')
    return pools, validation


def branch_seed(seed, name, step):
    return int(fingerprint([seed, name, step])[:15], 16)


def batch_for(pool, sampler, cfg, name, step, device):
    row = pool[sampler.next()]
    generator = torch.Generator().manual_seed(branch_seed(cfg['seed'], name, step))
    flip = bool(torch.rand((), generator=generator) < .5)
    target = 'gt_mask_path' if name == 'labeled' else ('unused' if name == 'unlabeled' else 'pseudo_mask_path')
    batch = load_sample(row, cfg['data']['image_size'], device, target=target, flip=flip)
    return batch, dict(sample_id=row['sample_id'], flip=flip)


@torch.no_grad()
def validation_report(model, rows, cfg, device):
    previous = model.training
    random_state = rng_state()
    try:
        model.eval()
        records = []
        for row in rows:
            batch = load_sample(row, cfg['data']['image_size'], device, target='gt_mask_path')
            probability = restore_probability(model.forward_probability(batch['image']), batch['info'])
            with Image.open(row['gt_mask_path']) as raw:
                mask = np.asarray(raw.convert('L'))
            with Image.open(row['fov_path']) as raw:
                valid = np.asarray(raw.convert('L'))
            metrics = segmentation_metrics(probability, mask, valid, cfg['evaluation']['threshold'])
            dataset = 'DRIVE' if row['sample_id'].startswith('drive_') else (
                'STARE' if row['sample_id'].startswith('stare_') else 'mock')
            records.append(dict(sample_id=row['sample_id'], dataset=dataset,
                                **{k: metrics[k] for k in ('dice', 'recall', 'precision', 'cldice', 'fpr')}))
        def average(items):
            return {key: float(np.mean([r[key] for r in items if r[key] is not None]))
                    if any(r[key] is not None for r in items) else None
                    for key in ('dice', 'recall', 'precision', 'cldice', 'fpr')}
        result = dict(overall=average(records), datasets={name: average([r for r in records if r['dataset'] == name])
                     for name in sorted({r['dataset'] for r in records})}, records=records)
        if result['overall']['dice'] is None:
            raise ValueError('验证Dice未定义')
        return result
    finally:
        model.train(previous)
        restore_rng(random_state)


def finite_update(model, optimizer, scaler, backward, gradient_clip, use_amp, on_retry):
    """Retry the SAME batch after AMP overflow; commit exactly one optimizer update."""
    buffers = {key: value.clone() for key, value in model.named_buffers()}
    random_state = rng_state()
    retries = 0
    for attempt in range(9):
        if attempt:
            with torch.no_grad():
                for key, value in model.named_buffers():
                    value.copy_(buffers[key])
            restore_rng(random_state)
        optimizer.zero_grad(set_to_none=True)
        # FP32 is a last resort for a persistently overflowing batch.
        attempt_amp = use_amp and attempt < 7
        log = backward(attempt_amp)
        if any(not math.isfinite(value) for key, value in log.items() if key.startswith('loss_')):
            raise RuntimeError('损失非有限，停止更新；详见样本与数值诊断')
        scaler.unscale_(optimizer)
        try:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=True)
        except RuntimeError as error:
            if 'non-finite' not in str(error):
                raise
            diagnostics = dict(attempt=attempt+1, scale_before=float(scaler.get_scale()),
                nonfinite_parameters=[key for key, param in model.named_parameters()
                                      if param.grad is not None and not bool(torch.isfinite(param.grad).all())],
                losses={key: value for key, value in log.items() if key.startswith('loss_')},
                samples={key: log[key] for key in ('a', 'c', 'u') if key in log},
                amp=attempt_amp)
            if not scaler.is_enabled() or attempt == 8:
                on_retry(dict(diagnostics, terminal=True))
                raise RuntimeError('同批次重试后梯度仍非有限，已停止且未更新参数') from error
            # unscale_ has populated the scaler's overflow bookkeeping. update()
            # reduces the scale and resets that bookkeeping without stepping Adam.
            scaler.update(new_scale=scaler.get_scale()*scaler.get_backoff_factor())
            retries += 1
            on_retry(dict(diagnostics, scale_after=float(scaler.get_scale()), terminal=False))
            continue
        scaler.step(optimizer)
        scaler.update()
        return dict(log, gradient_norm=float(norm), amp_retries=retries,
                    amp_scale=float(scaler.get_scale()), fp32_fallback=bool(use_amp and not attempt_amp))
    raise AssertionError('unreachable')


def bind_launch(folder, launch, allow_fix=False):
    """Keep the original scientific/checkpoint identity; separately audit this numerical fix."""
    path = folder/'launch.json'
    if not path.exists():
        atomic_json(path, launch)
        return launch
    old = read_json(path)
    if old == launch:
        return old
    previous, current = copy.deepcopy(old), copy.deepcopy(launch)
    previous.pop('implementation', None)
    current.pop('implementation', None)
    changed = {name for name in set(old['implementation']) | set(launch['implementation'])
               if old['implementation'].get(name) != launch['implementation'].get(name)}
    record_path = folder/'numerical_repair.json'
    record = dict(original_launch_sha256=sha256(path), implementation=launch['implementation'],
                  policy='AMP overflow: restore buffers/RNG, lower scale, retry same batch; at most one update')
    previously_accepted = record_path.exists() and read_json(record_path) == record
    if previous != current or changed != {'scripts/run_student_ablation.py'} or not (allow_fix or previously_accepted):
        raise ValueError('来源/预算/配置变化，请使用新的运行目录；已知数值修复首次续跑需 --resume-numerical-fix')
    atomic_json(record_path, record)
    target = folder/'numerical_repair_source/scripts/run_student_ablation.py'
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PROJECT/'scripts/run_student_ablation.py', target)
    message('已登记AMP数值修复；保留原始配置、检查点依赖及S0结果，修复实现另存快照')
    return old


def train_group(name, weight_c, weight_u, cfg, launch, warmup, pools, validation, reporter, args):
    cfg = copy.deepcopy(cfg)
    cfg['training'].update(lambda_c=weight_c, lambda_u=weight_u)
    folder = args.run_dir/name
    folder.mkdir(parents=True, exist_ok=True)
    dependencies = dict(launch=fingerprint(launch), group=name)
    result_path = folder/'result.json'
    if result_path.is_file():
        result = read_json(result_path)
        if result['dependencies'] != dependencies:
            raise ValueError('已完成组的配置发生变化')
        reporter.update('复用已完成结果', group=name, step=args.steps)
        return result
    seed_everything(cfg['seed'])
    device = torch.device(args.device)
    model = load_model(warmup, 'student', SegmentationCore(cfg).to(device))
    models = dict(student=model)
    if weight_u:
        models['teacher'] = make_teacher(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['training']['student_lr'])
    optimizers = dict(student=optimizer)
    schedulers = dict(student=torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.))
    use_amp = cfg['training']['amp'] and device.type == 'cuda'
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    names = ['labeled'] + (['synthetic'] if weight_c else []) + (['unlabeled'] if weight_u else [])
    samplers = {n: StatefulSampler(len(pools[n]), branch_seed(cfg['seed'], n, 0)) for n in names}
    last, best = folder/'student_last.pt', folder/'student_best.pt'
    step, updates, best_score, best_step = 0, 0, None, 0

    def save(path, done):
        save_checkpoint(path, 'train-student-teacher', done, models, optimizers, schedulers, scaler,
                        samplers, cfg, launch['data_version'], dependencies, updates, best_score,
                        round_info=dict(best_step=best_step))

    if last.exists():
        state = read_checkpoint(last, cfg, launch['data_version'], 'train-student-teacher', dependencies)
        restore_training(state, models, optimizers, schedulers, scaler, samplers)
        step, updates, best_score = state['step'], state['ema_steps'], state['best_score']
        best_step = state['round_info']['best_step']
        # An interrupted checkpoint can leave logs ahead of the saved optimizer state.
        for filename in ('training.jsonl', 'validation.jsonl'):
            path = folder/filename
            if path.exists():
                rows = [r for r in read_rows(path) if r['step'] <= step]
                archive = folder/(filename+'.before_resume')
                if not archive.exists():
                    shutil.copyfile(path, archive)
                path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
        message(f'{name} 从已保存的第{step}步恢复，优化器/采样器/随机数状态一并恢复')
    else:
        reporter.update('评估并保存第0步候选', group=name, step=0)
        tick = time.monotonic()
        initial = validation_report(model, validation, cfg, device)
        reporter.validation_seconds = time.monotonic()-tick
        best_score = initial['overall']['dice']
        atomic_json(folder/'baseline.json', initial)
        (folder/'validation.jsonl').write_text(json.dumps(dict(step=0, **initial), ensure_ascii=False)+'\n')
        save(best, 0)
        save(last, 0)
        message(f'{name} 第0步验证 Dice={best_score:.4%}（已纳入最佳候选）')
    # If interruption happened between writing best and last, roll best back consistently.
    best_state = read_checkpoint(best, cfg, launch['data_version'], 'train-student-teacher', dependencies)
    if best_state['step'] > step:
        # The previous best is kept until the new last state has been committed.
        backup = folder/'student_best.previous.pt'
        if backup.exists():
            shutil.copyfile(backup, best)
        else:
            raise ValueError('最佳权重超前且缺少恢复副本')
    del best_state
    # Timing learned in a previous session remains useful before the first new steps.
    existing = read_rows(folder/'training.jsonl') if (folder/'training.jsonl').exists() else []
    timings = [r['seconds'] for r in existing[-100:]]
    if timings:
        reporter.rates[name] = float(np.mean(timings))
        reporter.measured.add(name)
    reporter.update('开始训练', group=name, step=step)
    training_log = (folder/'training.jsonl').open('a', encoding='utf-8', buffering=1)
    validation_log = (folder/'validation.jsonl').open('a', encoding='utf-8', buffering=1)
    try:
        for index in range(step, args.steps):
            tick = time.monotonic()
            model.train()
            a, a_info = batch_for(pools['labeled'], samplers['labeled'], cfg, 'labeled', index, device)
            if weight_c:
                c, c_info = batch_for(pools['synthetic'], samplers['synthetic'], cfg, 'synthetic', index, device)
            if weight_u:
                u, u_info = batch_for(pools['unlabeled'], samplers['unlabeled'], cfg, 'unlabeled', index, device)

            def backward(attempt_amp):
                with torch.autocast(device_type=device.type, enabled=attempt_amp):
                    loss_a = segmentation_loss(model.forward_probability(a['image']), a['mask'], a['valid']*a['weight'])
                scaler.scale(loss_a).backward()
                log = dict(step=index+1, group=name, a=a_info, loss_a=float(loss_a.detach()))
                if weight_c:
                    with torch.autocast(device_type=device.type, enabled=attempt_amp):
                        loss_c = segmentation_loss(model.forward_probability(c['image']), c['mask'], c['valid']*c['weight'])
                    scaler.scale(weight_c*loss_c).backward()
                    log.update(c=c_info, loss_c=float(loss_c.detach()))
                if weight_u:
                    # U draws must never advance the random stream used by the other branches.
                    random_state = rng_state()
                    try:
                        torch.manual_seed(branch_seed(cfg['seed'], 'u_appearance', index))
                        q, reliable, stats = uncertainty_target(models['teacher'], u['image'], u['valid'],
                            cfg['training']['weak_predictions'], cfg['training']['confidence_threshold'],
                            cfg['training']['uncertainty_threshold'])
                        effective_u = weight_u*min(1., updates/max(cfg['training']['u_ramp_steps'], 1))
                        with torch.autocast(device_type=device.type, enabled=attempt_amp):
                            loss_u = masked_bce(model.forward_probability(appearance(u['image'], .12)), q, reliable)
                        scaler.scale(effective_u*loss_u).backward()
                    finally:
                        restore_rng(random_state)
                    foreground = (q >= .5)*u['valid']
                    log.update(u=u_info, loss_u=float(loss_u.detach()), lambda_u=effective_u,
                               teacher_foreground_fraction=float(foreground.sum()/u['valid'].sum().clamp_min(1)),
                               foreground_selection_recall=float((foreground*reliable).sum()/foreground.sum().clamp_min(1)),
                               **stats)
                return log

            def retry(details):
                with (folder/'numerical_events.jsonl').open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(dict(step=index+1, **details), ensure_ascii=False)+'\n')
                message(f'{name} 第{index+1}步梯度溢出，损失={details["losses"]}；'
                        + ('重试未恢复，停止' if details['terminal'] else
                           f'缩放 {details["scale_before"]:g}→{details["scale_after"]:g}，用同一批样本重试'))
                reporter.update('同批次梯度重试', group=name, step=index, attempted_step=index+1)

            log = finite_update(model, optimizer, scaler, backward, cfg['training']['gradient_clip'], use_amp, retry)
            schedulers['student'].step()
            updates += 1
            if weight_u:
                update_ema(model, models['teacher'], cfg['training']['ema_decay'])
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            log.update(seconds=time.monotonic()-tick, updates=updates)
            training_log.write(json.dumps(log, ensure_ascii=False)+'\n')
            timings.append(log['seconds'])
            if len(timings) >= 10:
                reporter.rates[name] = float(np.mean(timings[-100:]))
                reporter.measured.add(name)
            done = index+1
            reporter.done[name] = done
            reporter.active_group, reporter.active_step = name, done
            if done % args.validate_every == 0 or done == args.steps:
                reporter.update('正在验证', group=name, step=done)
                tick = time.monotonic()
                report = validation_report(model, validation, cfg, device)
                reporter.validation_seconds = time.monotonic()-tick
                validation_log.write(json.dumps(dict(step=done, **report), ensure_ascii=False)+'\n')
                score = report['overall']['dice']
                if score > best_score:
                    best_score, best_step = score, done
                    shutil.copyfile(best, folder/'student_best.previous.pt')
                    save(best, done)
                tick = time.monotonic()
                save(last, done)
                reporter.checkpoint_seconds = time.monotonic()-tick
                message(f'{name} 验证 Dice={score:.4%}；最佳={best_score:.4%}（第{best_step}步）；'
                        + '；'.join(f'{key} Dice={val["dice"]:.4%}' for key, val in report['datasets'].items()))
                reporter.update('验证及检查点保存完成', group=name, step=done,
                                latest_validation=score, best_validation=best_score, best_step=best_step)
            elif done % args.log_every == 0 or done == 1:
                reporter.update('训练中', group=name, step=done)
    finally:
        training_log.close()
        validation_log.close()
    selected = read_checkpoint(best, cfg, launch['data_version'], 'train-student-teacher', dependencies)
    model = load_model(selected, 'student', model)
    result = dict(group=name, dependencies=dependencies, steps=args.steps, best_step=best_step,
                  best_validation=validation_report(model, validation, cfg, device),
                  baseline=read_json(folder/'baseline.json'), best_checkpoint=str(best.resolve()))
    atomic_json(result_path, result)
    return result


def write_results(folder, results):
    baseline = results[0]['baseline']['overall']['dice']
    rows = []
    for result in results:
        score = result['best_validation']['overall']['dice']
        rows.append(dict(group=result['group'], steps=result['steps'], best_step=result['best_step'],
                         validation_dice=score, delta_baseline_pp=100*(score-baseline),
                         **{name+'_dice': value['dice'] for name, value in result['best_validation']['datasets'].items()}))
    for index, row in enumerate(rows):
        row['delta_previous_group_pp'] = None if not index else 100*(row['validation_dice']-rows[index-1]['validation_dice'])
    with (folder/'comparison.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(folder/'result.json', dict(groups=results, comparison=rows,
                note='仅独立验证集；第0步可胜出；现有测试集未用于本次调参'))
    text = ['# S0/S1/S2 学生消融结果', '', '固定预热最佳权重、同一2-B合成缓存，按验证集选择，包含第0步候选。', '',
            '|组别|最佳步数|验证Dice|相对预热变化|相对上一组变化|', '|---|---:|---:|---:|---:|']
    for row in rows:
        delta = '—' if row['delta_previous_group_pp'] is None else f'{row["delta_previous_group_pp"]:+.4f} pp'
        text.append(f'|{row["group"]}|{row["best_step"]}|{row["validation_dice"]:.4%}|{row["delta_baseline_pp"]:+.4f} pp|{delta}|')
    text += ['', '逐数据集成绩见 comparison.csv；逐次验证及病例指标见各组 validation.jsonl。',
             'S1−S0用于判断C的增益；S2−S1用于判断U的增益。本次单种子结果用于选择后续方向。']
    (folder/'结果说明.md').write_text('\n'.join(text)+'\n', encoding='utf-8')


def run(args):
    torch.set_num_threads(2)
    message('读取8K预热最佳权重及第250步G0缓存来源（不训练生成器）')
    cfg, launch, warmup, version = configure(args)
    if args.check_only:
        message(f'入口核对通过；每组{args.steps}步，共{args.steps*3}次更新；起点预热第{warmup["step"]}步；'
                f'候选G0第{launch["selected_g0_step"]}步；设备{args.device}。完整数据哈希在正式运行准备阶段核验。')
        return
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA不可用')
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with RunLock(args.run_dir/'training.lock'):
        launch = bind_launch(args.run_dir, launch, getattr(args, 'resume_numerical_fix', False))
        # Preserve exactly the new implementation used by this run.
        snapshot = args.run_dir/'source_snapshot'
        snapshot.mkdir(exist_ok=True)
        for filename in SOURCES:
            target = snapshot/filename
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(PROJECT/filename, target)
        historical_log = Path(launch['cache_run'])/'training.jsonl'
        historical = [r['seconds'] for r in read_rows(historical_log)
                      if r.get('stage') == 'train-student-teacher' and r.get('seconds', 0) > 0] if historical_log.exists() else []
        initial_rate = float(np.mean(historical[-500:])) if historical else 1.
        reporter = Reporter(args.run_dir, args.steps, initial_rate)
        reporter.extra['validate_every'] = args.validate_every
        try:
            if (args.run_dir/'result.json').exists():
                reporter.done = dict.fromkeys(reporter.done, args.steps)
                reporter.update('三组此前已完成，直接复用结果', state='complete')
                return
            for group, _, _ in GROUPS:
                path = args.run_dir/group/'student_last.pt'
                if path.exists():
                    state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
                    reporter.done[group] = state['step']
                    del state
            reporter.update('准备数据，训练预计耗时不含准备阶段')
            pools, validation = prepare_data(cfg, launch, version, reporter)
            atomic_json(args.run_dir/'data_report.json', dict(data_version=launch['data_version'],
                        pools={k: len(v) for k, v in pools.items()}, validation=len(validation)))
            message('数据核验完成：'+str({k: len(v) for k, v in pools.items()})+f'；验证{len(validation)}张')
            results = []
            for name, weight_c, weight_u in GROUPS:
                results.append(train_group(name, weight_c, weight_u, cfg, launch, warmup, pools, validation, reporter, args))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            write_results(args.run_dir, results)
            reporter.update('S0/S1/S2全部完成', state='complete')
        except BaseException as error:
            reporter.update('运行中断，请检查日志', state='failed', error=str(error))
            raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run', type=Path, default=PROJECT/'runs/geobridge_ts/joint_8k_20261214')
    p.add_argument('--cache-run', type=Path, default=PROJECT/'runs/geobridge_ts/joint_8k_2b_compare_20261215')
    p.add_argument('--run-dir', type=Path, default=PROJECT/'runs/geobridge_ts/student_ablation_8k_20261215')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--validate-every', type=int, default=250)
    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--resume-numerical-fix', action='store_true',
                   help='登记同批次AMP重试修复，保留原实验身份及完成组；不允许改变科学参数')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    if min(args.steps, args.validate_every, args.log_every) < 1:
        raise SystemExit('步数、验证与日志间隔必须为正数')
    run(args)
