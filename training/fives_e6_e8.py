"""Paired fixed-update experiments, validation diagnostics and exact restart."""
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps
import torch

from configuration import fingerprint, sha256
from data.fives_e6_e8 import DOMAINS, METHODS, read
from data.fives_four_methods import read_jsonl, save_image
from data.fundus_manifest import atomic_json
from data.paired_pseudo import StatefulSampler, restore_probability
from model.method_suite import primary_logits
from training.checkpoints import rng_state, restore_rng, seed_everything, state_fingerprint
from training.evaluation import segmentation_metrics, pr_auc, ratio
from training.fives_four_methods import (_batch, _cached_image, _native_masks, augmentation,
                                         base_weights, build_model, save_state, segmentation,
                                         structure_loss, run_evaluation)
from training.suite_reports import save_curve, write_csv

METRICS = ('dice', 'precision', 'recall', 'cldice', 'pr_auc')


def make_plan(cfg, prepared):
    jobs = []
    for seed in cfg['seeds']:
        for method in METHODS:
            jobs.append(dict(id=f'{seed}_{method}_pretrain', kind='pretrain', seed=seed,
                             count=None, method=method, pool=method, deps=[],
                             steps=cfg['pretrain_steps'], three_epochs=3*prepared['counts'][method],
                             structure=method != 'E8'))
        for method in (*METHODS, 'H'):
            control = method == 'H'
            for count in cfg['human_controls'] if control else cfg['counts']:
                jobs.append(dict(id=f'{seed}_{method}_{count}', seed=seed, method=method,
                                 kind='control' if control else 'finetune', count=count,
                                 pool='train_'+str(count), steps=cfg['finetune_steps'], structure=False,
                                 deps=[] if control else [f'{seed}_{method}_pretrain']))
    barrier = [j['id'] for j in jobs]
    for j in list(jobs):
        if j['kind'] != 'pretrain':
            jobs.append(dict(id='evaluate_'+j['id'], kind='evaluate', method=j['method'],
                             seed=j['seed'], count=j['count'], source=j['id'], deps=barrier,
                             steps=sum(prepared['counts'][d+'_test'] for d in DOMAINS)))
    return jobs


def restore_map(array, row, transform=None, binary=False):
    """Remove known letterbox padding before native-coordinate resampling."""
    target = (row['width'], row['height'])
    if transform is None:
        if array.shape != target[::-1]:
            raise ValueError(f'原图尺寸错误 {row["sample_id"]}')
        return array
    x, y, w, h = (transform[k] for k in ('left', 'top', 'width', 'height'))
    if (array.shape != (transform['canvas'],)*2 or min(x, y) < 0 or min(w, h) <= 0
            or x+w > array.shape[1] or y+h > array.shape[0]
            or (transform['original_width'], transform['original_height']) != target):
        raise ValueError(f'填充或裁切坐标错误 {row["sample_id"]}')
    interp = Image.Resampling.NEAREST if binary else Image.Resampling.BILINEAR
    return np.asarray(Image.fromarray(array[y:y+h, x:x+w]).resize(target, interp))


def means(rows, keys=METRICS):
    return {k: float(np.mean([r[k] for r in rows])) if all(r[k] is not None for r in rows)
            else None for k in keys}


def scaling_control(rows, folder):
    records = []
    for r in rows:
        mask = restore_map(_cached_image(r['cached_mask']), r, r['transform'], True) > 0
        truth, valid = _native_masks(r['gt_mask_path'], r['fov_path'])
        scores = segmentation_metrics(mask, truth, valid, .5, compute_auc=False)
        records.append(dict(sample_id=r['sample_id'], **scores))
    write_csv(folder/'validation_resampling.csv', records)
    atomic_json(folder/'validation_resampling.json', means(records))


def error_panels(row, pred, truth, valid, folder):
    dest = folder/row['sample_id']
    with Image.open(row['image_path']) as raw:
        image = ImageOps.exif_transpose(raw).convert('RGB')
    save_image(dest/'image.png', image)
    for name, arr in [('truth', truth), ('prediction', pred), ('FN', truth & ~pred), ('FP', ~truth & pred)]:
        save_image(dest/(name+'.png'), (arr & valid).astype('uint8')*255)
    rgb = np.array(image)
    rgb[truth & ~pred & valid] = (255, 0, 0)
    rgb[~truth & pred & valid] = (0, 100, 255)
    h, w = truth.shape
    region = Image.fromarray(rgb).crop((3*w//8, 3*h//8, 5*w//8, 5*h//8))
    save_image(dest/'zoom_red_FN_blue_FP.png', region.resize((w, h)))


@torch.inference_mode()
def diagnose(model, rows, device, folder, *, sweep=False, fit=False, cases=0):
    model.eval()
    folder.mkdir(parents=True, exist_ok=True)
    records, curve = [], []
    for i, r in enumerate(rows):
        x = torch.from_numpy(_cached_image(r['cached_image']).copy()).permute(2, 0, 1)[None]
        prob = primary_logits(model(x.to(device).float()/255))[0, 0].sigmoid()
        if fit:
            prob = prob.cpu().numpy()
            truth, valid = _native_masks(r['cached_mask'], r['cached_fov'])
        else:
            prob = restore_probability(prob, r['transform'])
            truth, valid = _native_masks(r['gt_mask_path'], r['fov_path'])
        if not np.isfinite(prob).all():
            raise FloatingPointError(r['sample_id'])
        scores = segmentation_metrics(prob, truth, valid, .5, compute_auc=False)
        if sweep:
            p, g = prob[valid], truth[valid]
            scores['pr_auc'] = pr_auc(g, p)
            positives = int(g.sum())
            for t in range(10, 91, 5):
                pred = p >= t/100
                tp, total = int((pred & g).sum()), int(pred.sum())
                curve.append(dict(sample_id=r['sample_id'], threshold=t/100,
                                  dice=ratio(2*tp, total+positives), precision=ratio(tp, total),
                                  recall=ratio(tp, positives)))
        records.append(dict(sample_id=r['sample_id'], **scores))
        if i < cases:
            error_panels(r, prob >= .5, truth, valid, folder)
    write_csv(folder/'metrics.csv', records)
    if curve:
        write_csv(folder/'thresholds.csv', curve)
    model.train()
    summary = means(records)
    if summary['dice'] is None:
        raise ValueError('存在未定义的 Dice')
    return summary


def checked_source(root, job_id, data):
    path = root/'jobs'/job_id/'selected.pt'
    result = read(path.parent/'training_result.json')
    if (result['job']['id'] != job_id or result['data_hash'] != data['data_hash']
            or result['selected_sha256'] != sha256(path)):
        raise ValueError(f'权重或数据指纹错误 {job_id}')
    return result


def run_training(cfg, data, job, root, device, resume=True, *, pseudo_only=False):
    folder = root/'jobs'/job['id']
    folder.mkdir(parents=True, exist_ok=True)
    pre = job['kind'] == 'pretrain'
    if pseudo_only and (not pre or job['deps'] or job['pool'] not in ('E6', 'E8')):
        raise ValueError('E9 只允许从随机初始化开始固定步数的 E6/E8 预训练')
    seed = job['seed']
    seed_everything(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = build_model(cfg, job['structure']).to(device)
    for name in ((job['pool'],) if pseudo_only else (job['pool'], 'validation', 'fit')):
        path = data['paths'][name]
        if sha256(path) != data['source_hashes'][path]:
            raise ValueError(f'训练清单发生变化 {path}')
    pool = read_jsonl(data['paths'][job['pool']])
    val = [] if pseudo_only else read_jsonl(data['paths']['validation'])
    fit = [] if pseudo_only else read_jsonl(data['paths']['fit'])
    initialization = 'random'
    if job['deps']:
        parent = job['deps'][0]
        result = checked_source(root, parent, data)
        state = torch.load(root/'jobs'/parent/'selected.pt', map_location='cpu', weights_only=True)
        if (state['step'] != cfg['pretrain_steps'] or state['data_hash'] != data['data_hash']
                or result['job']['seed'] != seed or result['job']['method'] != job['method']):
            raise ValueError('预训练来源或预算不符')
        model.load_state_dict(state['model'], strict=True)
        initialization = dict(source=parent, step=state['step'], sha256=result['selected_sha256'])
    initial_hash = state_fingerprint(base_weights(model.state_dict()))
    run = dict(job=job, initialization=initialization, base_sha256=initial_hash,
               data_hash=data['data_hash'], config_hash=fingerprint(cfg),
               manifest_sha256=sha256(data['paths'][job['pool']]),
               sample_ids=[r['sample_id'] for r in pool], mock=cfg['mock'])
    job_hash = fingerprint(run)
    atomic_json(folder/'config.json', run)
    groups = model.parameters() if pre else [
        dict(params=model.encoder.parameters(), lr=cfg['encoder_lr']),
        dict(params=[p for k, p in model.named_parameters() if not k.startswith('encoder.')],
             lr=cfg['decoder_lr'])]
    optimizer = torch.optim.AdamW(groups, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    sampler = StatefulSampler(len(pool), seed+int(pre))
    interval = cfg['pretrain_validate_every'] if pre else cfg['validate_every']
    start = 0
    best = None
    curve, trace, running = [], [], []
    visits = [0]*len(pool)
    last = folder/'last.pt'
    restored = resume and last.exists()
    if restored:
        state = torch.load(last, map_location='cpu', weights_only=False)
        if state['job_hash'] != job_hash:
            raise ValueError('断点配置或数据指纹不符')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        sampler.load_state_dict(state['sampler'])
        restore_rng(state['rng'], device)
        start, best, curve, trace, running, visits = (state[k] for k in
                ('step', 'best', 'curve', 'trace', 'running', 'visits'))
        del state
    began = time.time()

    def progress(step, stage):
        atomic_json(folder/'progress.json', dict(step=step, total=job['steps'], initial_step=start,
                    stage=stage, elapsed=time.time()-began, updated_at=time.time(), pid=os.getpid()))

    def weights(step, score, base=False):
        params = model.state_dict()
        return dict(model=base_weights(params) if base else params, step=step, val_dice=score,
                    job_hash=job_hash, data_hash=data['data_hash'])

    for step in range(start+1 if restored or pre else 0, job['steps']+1):
        if step:
            index = sampler.next()
            visits[index] += 1
            row = pool[index]
            aug_seed = seed+step*4+(100000 if pre else 0)
            if step <= cfg['trace_steps']:
                turns, flip = augmentation(aug_seed)
                trace.append(dict(step=step, sample_id=row['sample_id'], turns=turns, flip=flip))
            batch = _batch([row], [aug_seed], device, job['structure'])
            optimizer.zero_grad(set_to_none=True)
            output = model(batch['image'])
            seg = segmentation(primary_logits(output), batch)
            loss = seg
            if job['structure']:
                loss = loss+structure_loss(output, batch, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            running.append((loss.item(), seg.item()))
        final = step == job['steps']
        third = step == job.get('three_epochs')
        reporting = final or third or step % interval == 0
        if reporting:
            progress(step, 'checkpoint' if pseudo_only else 'validation')
            scores = {'dice': None} if pseudo_only else diagnose(
                model, val, device, folder/'validation'/str(step), sweep=pre,
                cases=cfg['case_count'] if final or not step else 0)
            score = scores['dice']
            if not pseudo_only and (pre or step == 0 or final):
                fit_metrics = diagnose(model, fit, device, folder/'training_fit'/str(step), fit=True)
                scores.update({'fit_'+k: fit_metrics[k] for k in ('dice', 'precision', 'recall')})
            if third:
                save_state(folder/'three_epochs.pt', weights(step, score))
            if (pre and final) or (not pre and (best is None or score > best['dice'])):
                best = dict(step=step, dice=score)
                save_state(folder/'selected.pt', weights(step, score, base=True))
            total, seg_mean = map(float, np.mean(running, axis=0)) if running else (None, None)
            curve.append(dict(phase=job['kind'], step=step, loss=total, segmentation=seg_mean,
                              auxiliary=total-seg_mean if job['structure'] else None,
                              encoder_lr=optimizer.param_groups[0]['lr'], decoder_lr=optimizer.param_groups[-1]['lr'],
                              source_val_dice=score, **scores))
            running = []
            save_curve(folder, [{k: r.get(k) for k in curve[0]} for r in curve])
            print(job['id'], step, score, flush=True)
        if reporting or step % cfg['checkpoint_every'] == 0:
            save_state(last, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                       sampler=sampler.state_dict(), rng=rng_state(device), job_hash=job_hash,
                       step=step, best=best, trace=trace, visits=visits, curve=curve, running=running))
        if reporting or step % 20 == 0:
            progress(step, 'training')
    save_state(folder/'final.pt', weights(job['steps'], curve[-1]['dice']))
    selected = torch.load(folder/'selected.pt', map_location='cpu', weights_only=True)
    if selected['step'] != best['step'] or selected['job_hash'] != job_hash:
        raise ValueError('选模断点不一致')
    if not pre:
        model.load_state_dict(selected['model'], strict=True)
        diagnose(model, val, device, folder/'selected_validation', cases=cfg['case_count'])
        diagnose(model, fit, device, folder/'selected_training_fit', fit=True)
    write_csv(folder/'trace.csv', trace)
    write_csv(folder/'visits.csv', [dict(sample_id=r['sample_id'], visits=n) for r, n in zip(pool, visits)])
    atomic_json(folder/'training_result.json', dict(run, selected_step=selected['step'],
                selected_val_dice=best['dice'], selected_sha256=sha256(folder/'selected.pt'),
                unique_seen=sum(n > 0 for n in visits), repeats=sum(max(0, n-1) for n in visits),
                used_finetune_updates=bool(best['step']) if not pre else None,
                trace=trace, initial=curve[0] if not pre else None, final=curve[-1],
                selected=next(r for r in curve if r['step'] == best['step'])))


def execute(cfg, data, job, root, device):
    if job['kind'] != 'evaluate':
        return run_training(cfg, data, job, root, device)
    for dep in job['deps']:
        if not (root/'jobs'/dep/'training_result.json').is_file():
            raise ValueError(f'选模未完成 {dep}')
    for seed in cfg['seeds']:
        paired = [read(root/'jobs'/f'{seed}_{m}_pretrain'/'training_result.json') for m in ('E6','E8')]
        if any(paired[0][key] != paired[1][key] for key in ('base_sha256','manifest_sha256','trace')):
            raise ValueError(f'E6/E8 初始化、训练池或增强不配对 {seed}')
    for domain in DOMAINS:
        path = data['paths'][domain+'_test']
        if sha256(path) != data['source_hashes'][path]:
            raise ValueError(f'测试清单发生变化 {path}')
    source = checked_source(root, job['source'], data)
    previous = root/'jobs'/job['id']/'config.json'
    if previous.exists() and read(previous)['source_sha256'] != source['selected_sha256']:
        raise ValueError('评估权重改变，拒绝复用旧预测')
    run_evaluation(cfg, data, job, root, device)
