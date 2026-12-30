"""E9: evaluate the fixed, pre-finetuning E8/E6 models on a read-only study."""
import os
from pathlib import Path
import re
import shutil
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from configuration import fingerprint, sha256
from data.fives_e6_e8 import canonical, read, unique
from data.fives_four_methods import read_jsonl, cache_hashes, save_image
from data.fundus_manifest import atomic_json
from data.paired_pseudo import restore_probability
from training.checkpoints import state_fingerprint
from training.evaluation import segmentation_metrics
from training.fives_e6_e8 import make_plan, run_training
from training.fives_four_methods import _cached_image, base_weights, build_model
from training.suite_evaluation import METRICS
from training.suite_reports import write_csv
from training.fives_pseudo_reports import export

METHODS = {'E9-A': 'E8', 'E9-B': 'E6'}
FILES = ('mask.png', 'prob.npy', 'error.png', 'overlay.png')


def bind(path, record):
    if path.exists() and read(path) != record:
        raise ValueError(f'输入或来源已改变，请改用新输出目录 {path}')
    atomic_json(path, record)


def progress(root, state, **details):
    atomic_json(root/'status.json', dict(state=state, pid=os.getpid(), updated=time.time(), **details))


def manifests(history, seed, mock):
    cfg = read(history/'config.json')
    data = read(history/'data/prepared.json')
    if (cfg['mock'] != mock or data['mock'] != mock or seed not in cfg['seeds']
            or fingerprint(cfg) != data['config_hash'] or fingerprint(data['files']) != data['data_hash']):
        raise ValueError('E6/E8 配置、种子、数据或模拟标志不匹配')
    if data['pool_hashes']['E6'] != data['pool_hashes']['E8']:
        raise ValueError('E6/E8 训练池不一致')
    datasets = {}
    for key, size in [('E6', 920), ('E8', 920), ('fives_test', 200), ('drive_test', 20), ('stare_test', 20)]:
        path = data['paths'][key]
        digest = sha256(path)
        if digest != data['source_hashes'][path] or digest != data['files'][path]:
            raise ValueError(f'清单校验失败 {path}')
        rows = read_jsonl(path)
        if len(rows) != data['counts'][key] or (not mock and len(rows) != size):
            raise ValueError(f'{key} 数量错误')
        if key in ('E6', 'E8'):
            if digest != data['pool_hashes'][key]:
                raise ValueError('训练池指纹不符')
            if key == 'E8':
                continue
            domain = 'kaggle'
        else:
            domain = key.removesuffix('_test')
        for r in rows:
            if (not re.fullmatch(r'[A-Za-z0-9_-]+', r['sample_id']) or r['domain'] != domain
                    or bool(r.get('mock')) != mock or r['transform']['canvas'] != cfg['image_size']):
                raise ValueError(f'清单行错误 {r["sample_id"]}')
            if domain == 'kaggle':
                if (r['part'] != 'part_01' or r['split'] != 'train' or r.get('gt_mask_path')
                        or r['label_key'] != 'pseudo_mask_path' or (not mock and canonical(r) != r)):
                    raise ValueError('仅允许新 part_01 伪标签')
            elif r['official_split'] != 'test' or r['split'] != 'test' or r['label_key'] != 'gt_mask_path':
                raise ValueError('只允许固定测试集')
        datasets[domain] = rows
    # E6 and E8 intentionally point at the same 920-image pseudo-label pool.
    # A global image-hash uniqueness check therefore rejects the very reuse
    # that E9 is designed to evaluate. Keep sample IDs unique globally and
    # reject image leakage only when the same bytes cross dataset domains.
    all_rows = sum(datasets.values(), [])
    unique(all_rows)
    image_domains = {}
    for domain, rows in datasets.items():
        for row in rows:
            image_domains.setdefault(row['image_sha256'], set()).add(domain)
    leaked = {digest: sorted(domains) for digest, domains in image_domains.items()
              if len(domains) > 1}
    if leaked:
        digest, domains = next(iter(leaked.items()))
        raise ValueError(f'跨数据域重复 image_sha256 {digest} {domains}')
    return cfg, data, datasets


def check_files(rows, *, training=False):
    for r in rows:
        files = cache_hashes(r)
        if not training:
            files.pop('cached_structure', None)
        files.update(image_path=r['image_sha256'])
        files[r['label_key']] = r['label_sha256']
        for key, expected in files.items():
            if sha256(r[key]) != expected:
                raise ValueError(f'数据或缓存已改变 {r[key]}')


def fixed_weights(folder, job, cfg, data, path, step):
    """Require the exact pretraining job and manifest, including for three_epochs.pt."""
    run = read(folder/'config.json')
    if (run['job'] != job or run['initialization'] != 'random' or run['mock'] != cfg['mock']
            or run['config_hash'] != fingerprint(cfg) or run['data_hash'] != data['data_hash']
            or run['manifest_sha256'] != data['pool_hashes'][job['method']]):
        raise ValueError(f'预训练来源不匹配 {folder}')
    # Only last.pt (local trainer restart state) also contains numpy RNG state.
    state = torch.load(path, map_location='cpu', weights_only=path.name != 'last.pt')
    if (state['step'] != step or state['job_hash'] != fingerprint(run)
            or (path.name != 'last.pt' and state['data_hash'] != data['data_hash'])):
        raise ValueError(f'预训练步数或断点指纹不匹配 {path}')
    digest = sha256(path)
    if path.name == 'selected.pt' and (folder/'training_result.json').exists():
        result = read(folder/'training_result.json')
        if result['selected_step'] != step or result['selected_sha256'] != digest:
            raise ValueError(f'末步权重与训练记录不符 {path}')
    model = build_model(cfg)
    model.load_state_dict(base_weights(state['model']), strict=True)
    return model.eval(), dict(method=job['method'], step=step, path=str(path),
                              sha256=digest, model_hash=state_fingerprint(model.state_dict()),
                              data_hash=data['data_hash'], seed=job['seed'], mock=cfg['mock'])


def checkpoints(root, history, cfg, data, job, device, pool, include_three):
    hist = history/'jobs'/job['id']
    local = root/'jobs'/job['id']
    end = job['steps']
    for folder in (hist, local):
        path = next((folder/n for n in ('selected.pt', 'final.pt') if (folder/n).is_file()), None)
        if path:
            break
        last = folder/'last.pt'
        if last.is_file() and torch.load(last, map_location='cpu', weights_only=False)['step'] == end:
            path = last
            break
    if not path:
        folder = local
        progress(root, 'training', job=job['id'], detail=str(folder/'progress.json'))
        check_files(pool, training=True)
        run_training(cfg, data, job, root, device, resume=True, pseudo_only=True)
        path = folder/'selected.pt'
    yield fixed_weights(folder, job, cfg, data, path, end)
    if include_three and job['three_epochs'] < end:
        for source in (hist, local):
            third = source/'three_epochs.pt'
            if third.is_file():
                yield fixed_weights(source, job, cfg, data, third, job['three_epochs'])
                break


def matching_evaluation(history, source, domain, rows):
    """Historical test exports are eligible only for the very same fixed weights."""
    jobs = history/'jobs'
    for folder in sorted(jobs.glob(f"evaluate_{source['seed']}_{source['method']}_*")):
        path = folder/domain/'summary.json'
        if not path.exists():
            continue
        info = read(path)
        if (info['mock'] != source['mock'] or info['data_hash'] != source['data_hash']
                or info['threshold'] != .5 or info['dataset'] != domain
                or info['test_label_hashes'] != {r['sample_id']: r['label_sha256'] for r in rows}):
            continue
        if info['source_sha256'] == source['sha256']:
            return path.parent
        # A finetune job can select step zero. Reuse its predictions only if
        # every deployed tensor equals the pretraining model, never load it as E9.
        if info['selected_step'] == 0:
            parent = jobs/folder.name.removeprefix('evaluate_')
            candidate = parent/'selected.pt'
            if candidate.exists() and sha256(candidate) == info['source_sha256']:
                state = torch.load(candidate, map_location='cpu', weights_only=True)
                if state_fingerprint(state['model']) == source['model_hash']:
                    return path.parent
    return None


def originals(root, domain, row):
    folder = root/'inputs'/domain
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for key, name in [('image_path', 'image'), (row['label_key'], 'target')]:
        src = Path(row[key])
        dest = folder/(row['sample_id']+'.'+name+src.suffix)
        if not dest.exists():
            tmp = dest.with_name(dest.name+'.tmp')
            shutil.copyfile(src, tmp)
            tmp.replace(dest)
        paths.append(dest)
    return paths


def panel(folder, sid, inputs):
    image = Image.new('RGB', (5*320, 348), 'white')
    draw = ImageDraw.Draw(image)
    paths = [*inputs, *(folder/(sid+'.'+s) for s in ('mask.png', 'overlay.png', 'error.png'))]
    for i, (src, title) in enumerate(zip(paths, ('Image', 'Target', 'Student', 'Overlay', 'Red FN / Blue FP'))):
        with Image.open(src) as raw:
            rgb = ImageOps.exif_transpose(raw).convert('RGB')
            rgb.thumbnail((320, 320))
            image.paste(rgb, (i*320+(320-rgb.width)//2, 28+(320-rgb.height)//2))
        draw.text((i*320+5, 6), title, fill='black')
    save_image(folder/(sid+'.compare.png'), image)


def binary(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('L')) > 0


@torch.inference_mode()
def evaluate_one(model, device, r, folder, fit):
    sid = r['sample_id']
    x = torch.from_numpy(_cached_image(r['cached_image']).copy()).permute(2, 0, 1)[None]
    small = model(x.to(device).float()/255)[0, 0].sigmoid()
    if not torch.isfinite(small).all():
        raise FloatingPointError(sid)
    scores = dict(sample_id=sid)
    if fit:
        canvas = segmentation_metrics(small.cpu().numpy(), binary(r['cached_mask']),
                                      binary(r['cached_fov']), .5)
        scores.update({'canvas_'+k: canvas[k] for k in METRICS})
    prob = restore_probability(small, r['transform'])
    truth, valid = binary(r[r['label_key']]), binary(r['fov_path'])
    scores.update(segmentation_metrics(prob, truth, valid, .5))
    pred = prob >= .5
    np.save(folder/(sid+'.prob.npy'), prob)
    save_image(folder/(sid+'.mask.png'), pred.astype('uint8')*255)
    errors = np.zeros((*truth.shape, 3), dtype='uint8')
    errors[pred & truth & valid] = (0, 255, 0)
    errors[~pred & truth & valid] = (255, 0, 0)
    errors[pred & ~truth & valid] = (0, 0, 255)
    save_image(folder/(sid+'.error.png'), errors)
    del errors
    with Image.open(r['image_path']) as raw:
        rgb = np.array(ImageOps.exif_transpose(raw).convert('RGB'))
    use = pred & valid
    rgb[use] = .5*rgb[use] + [0, 127.5, 0]
    save_image(folder/(sid+'.overlay.png'), rgb)
    return scores


def evaluate(root, history, folder, source, domain, rows, model, device):
    folder.mkdir(parents=True, exist_ok=True)
    fit = domain == 'kaggle'
    old = None if fit else matching_evaluation(history, source, domain, rows)
    results = []
    started = time.time()
    for i, r in enumerate(rows, 1):
        sid = r['sample_id']
        inputs = originals(root, domain, r)
        done = folder/(sid+'.metrics.json')
        if done.is_file() and all((folder/(sid+'.'+s)).is_file() for s in (*FILES, 'compare.png')):
            record = read(done)
        else:
            if done.exists():
                done.unlink()
            if old and all((old/(sid+'.'+s)).is_file() for s in (*FILES, 'metrics.json')):
                record = read(old/done.name)
                if record['sample_id'] != sid:
                    raise ValueError(f'历史逐图结果 ID 不符 {sid}')
                for ext in FILES:
                    src = old/(sid+'.'+ext)
                    shutil.copyfile(src, folder/src.name)
                record['reused'] = str(old)
            else:
                record = evaluate_one(model, device, r, folder, fit)
                record['reused'] = ''
            panel(folder, sid, inputs)
            atomic_json(done, record)
        results.append(record)
        elapsed = time.time()-started
        progress(root, 'evaluating', job=folder.parent.name, domain=domain, step=i, total=len(rows),
                 eta_seconds=round(elapsed*(len(rows)-i)/i))
    write_csv(folder/'metrics.csv', results)
    keys = list(METRICS) + (['canvas_'+k for k in METRICS] if fit else [])
    summary = dict(total=len(rows), reused=sum(bool(r['reused']) for r in results))
    for key in keys:
        values = [r[key] for r in results if r[key] is not None]
        summary[key] = float(np.mean(values)) if values else None
        summary[key+'_n'] = len(values)
    atomic_json(folder/'summary.json', summary)
    return summary


def run(root, history, seed, device, include_three=True, mock=False):
    if root.is_relative_to(history) or history.is_relative_to(root):
        raise ValueError('实验九与历史目录必须隔离')
    progress(root, 'checking')
    cfg, data, datasets = manifests(history, seed, mock)
    bind(root/'run.json', dict(history=str(history), seed=seed, include_three=include_three,
                              mock=mock, data_hash=data['data_hash'], config_hash=fingerprint(cfg)))
    jobs = {j['method']: j for j in make_plan(cfg, data) if j['seed'] == seed and j['kind'] == 'pretrain'}
    check_files(datasets['kaggle'])
    checked = {'kaggle'}
    results = []
    for name, method in METHODS.items():
        for model, source in checkpoints(root, history, cfg, data, jobs[method], device,
                                         datasets['kaggle'], include_three):
            folder = root/name/str(source['step'])
            bind(folder/'source.json', source)
            print(name, source['step'], source['path'], flush=True)
            model.to(device)
            metrics = {}
            for d, rows in datasets.items():
                if d not in checked:
                    progress(root, 'checking', domain=d)
                    check_files(rows)
                    checked.add(d)
                metrics[d] = evaluate(root, history, folder/d, source, d, rows, model, device)
            results.append(dict(name=name, source=source, metrics=metrics))
            export(root, history, results, cfg, data)
            model.cpu()
    progress(root, 'completed', evaluated=len(results))
