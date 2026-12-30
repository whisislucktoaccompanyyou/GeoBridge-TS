"""Fixed FIVES subsets and lossless training caches for four-method experiments."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageOps

from configuration import fingerprint, sha256
from data.fundus_manifest import atomic_json, write_manifest
from data.local_fundus import FRAME, FOV_METHOD, estimate_fov, drive_rows
from data.cross_dataset import stare_rows
from data.method_suite import _perceptual_hash, read_aligned
from data.paired_pseudo import transform_info, letterbox
from data.suite_transforms import structure_targets
from pseudo_labels.jobs import RunLock

PROJECT = Path(__file__).resolve().parents[1]
PATHS = ('fives_root', 'drive_root', 'stare_images', 'stare_masks',
         'accepted_manifest', 'audit_manifest', 'output_dir', 'probability_root')


def load_config(path=None, output=None, smoke=False):
    path = Path(path or PROJECT / 'config/fives_four_methods.json').resolve()
    cfg = json.loads(path.read_text(encoding='utf-8'))
    for key in PATHS:
        if key not in cfg:
            continue
        cfg[key] = str((PROJECT / Path(cfg[key]).expanduser()).resolve())
    if output:
        cfg['output_dir'] = str(Path(output).expanduser().resolve())
    if smoke:
        cfg.update(mock=True, counts=[4, 8], image_size=32, base_channels=2, depth=2,
                   val_count=4, pretrain_epochs=1, warmup_steps=2,
                   continuation_steps=2, finetune_steps=4, validate_every=1,
                   checkpoint_every=1, consistency_ramp=2, metrics_workers=2)
        cfg['output_dir'] = str(Path(cfg['output_dir']) / 'smoke')
    if not cfg['counts'] or sorted(set(cfg['counts'])) != cfg['counts']:
        raise ValueError('counts 必须为升序且不重复')
    for key in ('image_size', 'base_channels', 'depth', 'val_count', 'pretrain_epochs',
                'warmup_steps', 'continuation_steps', 'finetune_steps', 'validate_every',
                'checkpoint_every', 'prepare_workers', 'metrics_workers', 'consistency_ramp'):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f'{key} 必须为正整数')
    # Zero is a valid no-human-label control. Its training branch is handled
    # by the experiment scheduler as a frozen pretrained checkpoint.
    if cfg['image_size'] % (2**cfg['depth']) or min(cfg['counts']) < 0:
        raise ValueError('画布或子集大小错误')
    if not 0 < cfg['confidence'] < 1 or not 0 <= cfg['ema_decay'] < 1:
        raise ValueError('教师置信度或 EMA 衰减错误')
    if cfg['warmup_steps'] + cfg['continuation_steps'] != cfg['finetune_steps']:
        raise ValueError('纯人工和微调的人工训练预算必须一致')
    return cfg


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines()
            if line.strip()]


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image, np.uint8))
    image.save(temp, format='PNG', compress_level=1)
    temp.replace(path)


def stamp(path):
    p = Path(path)
    stat = p.stat()
    return dict(path=str(p.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def subset_split(rows, val_count, counts, split_seed, sample_seed):
    """Class-balanced, nested image subsets, independent of labels and test scores."""
    classes = sorted({r['category'] for r in rows})
    if val_count % len(classes) or any(n % len(classes) for n in counts):
        raise ValueError('每档图片数和验证数必须能被类别数整除')
    groups, val = {}, []
    for category in classes:
        group = sorted([r for r in rows if r['category'] == category], key=lambda r: r['sample_id'])
        random.Random(f'val:{split_seed}:{category}').shuffle(group)
        n = val_count//len(classes)
        val.extend(dict(r, split='val') for r in group[:n])
        group = group[n:]
        random.Random(f'subsets:{sample_seed}:{category}').shuffle(group)
        groups[category] = group
    # Round robin keeps each prefix balanced across the four filename categories.
    order = [dict(groups[c][i], split='train') for i in range(min(map(len, groups.values())))
             for c in classes]
    if max(counts) > len(order):
        raise ValueError('可用人工训练池小于指定标注数')
    return {str(n): order[:n] for n in counts}, val, order


def _cache(entry):
    row, root, cfg = entry
    folder = Path(root) / 'cache' / row['sample_id']
    meta = folder / 'record.json'
    source_keys = ['image_path', row['label_key']]
    probability_path = None
    if row.get('domain') == 'kaggle' and cfg.get('probability_root'):
        image_path = Path(row['image_path'])
        probability_path = Path(cfg['probability_root']) / image_path.parent.name / (image_path.stem + '.npy')
        if not probability_path.is_file():
            raise FileNotFoundError(f'缺少 FR-UNet 概率图 {probability_path}')
        source_keys.append('probability_path')
        row = dict(row, probability_path=str(probability_path))
    if row.get('fov_path'):
        source_keys.append('fov_path')
    inputs = {key: stamp(row[key]) for key in source_keys}
    if cfg.get('verify_cache_hashes'):
        for key, source in inputs.items():
            source['sha256'] = sha256(row[key])
    signature = fingerprint(dict(inputs=inputs, size=cfg['image_size'],
                                 min_pixels=cfg['structure_min_pixels'],
                                 radius=cfg['structure_distance_radius']))
    if meta.is_file():
        previous = json.loads(meta.read_text())
        if previous['cache_signature'] == signature:
            for key in ('cached_image', 'cached_mask', 'cached_fov'):
                if not Path(previous[key]).is_file():
                    break
            else:
                if not cfg.get('verify_cache_hashes'):
                    return previous
                if (all(previous.get(k) == v for k, v in row.items())
                        and all(Path(previous[k]).is_file() and sha256(previous[k]) == digest
                                for k, digest in cache_hashes(previous).items())):
                    return previous
    with Image.open(row['image_path']) as image:
        rgb = ImageOps.exif_transpose(image).convert('RGB')
    digest = sha256(row['image_path'])
    if row.get('image_sha256', digest) != digest:
        raise ValueError(f'原图改变 {row["sample_id"]}')
    with Image.open(row[row['label_key']]) as raw:
        if raw.size != rgb.size or raw.getexif().get(274, 1) != 1:
            raise ValueError(f'标签尺寸或方向错误 {row["sample_id"]}')
        if raw.mode == 'RGB':
            arr = np.asarray(raw)
            if not (arr == arr[..., :1]).all():
                raise ValueError(f'人工 RGB 标签各通道不一致 {row["sample_id"]}')
        mask = raw.convert('L')
    if not np.isin(np.asarray(mask), [0, 255]).all():
        raise ValueError(f'标签不是 0/255 二值图 {row["sample_id"]}')
    mask_digest = sha256(row[row['label_key']])
    if row.get('pseudo_sha256', mask_digest) != mask_digest:
        raise ValueError(f'伪标签改变 {row["sample_id"]}')
    folder.mkdir(parents=True, exist_ok=True)
    if row.get('fov_path'):
        with Image.open(row['fov_path']) as raw:
            fov = raw.convert('L')
        if fov.size != rgb.size or not np.isin(np.asarray(fov), [0, 255]).all():
            raise ValueError(f'视野尺寸或像素错误 {row["sample_id"]}')
        if row.get('fov_sha256') and sha256(row['fov_path']) != row['fov_sha256']:
            raise ValueError(f'视野文件改变 {row["sample_id"]}')
    else:
        fov = Image.fromarray(estimate_fov(rgb))
        row = dict(row, fov_path=str(folder / 'native_fov.png'), fov_source=FOV_METHOD)
        save_image(row['fov_path'], fov)
    if not fov.getbbox():
        raise ValueError(f'空视野 {row["sample_id"]}')
    info = transform_info(*rgb.size, cfg['image_size'])
    canvas = Image.new('RGB', (cfg['image_size'], cfg['image_size']))
    canvas.paste(rgb.resize((info['width'], info['height']), Image.Resampling.BILINEAR),
                 (info['left'], info['top']))
    small_mask, small_fov = [letterbox(p, info, nearest=True) for p in (mask, fov)]
    for name, image in [('image', canvas), ('mask', small_mask), ('fov', small_fov)]:
        save_image(folder / (name+'.png'), image)
    result = dict(row, width=rgb.width, height=rgb.height, image_sha256=digest,
                  label_sha256=mask_digest, fov_sha256=sha256(row['fov_path']),
                  phash=f'{_perceptual_hash(rgb):016x}', cached_image=str(folder/'image.png'),
                  cached_mask=str(folder/'mask.png'), cached_fov=str(folder/'fov.png'),
                  transform=info, cache_signature=signature, input_stamps=inputs,
                  cached_sha256={name: sha256(folder/(name+'.png')) for name in ('image','mask','fov')})
    if row['domain'] == 'kaggle':
        import torch
        target, weight = structure_targets(
            torch.from_numpy(np.asarray(small_mask).copy()[None]).float()/255,
            torch.from_numpy(np.asarray(small_fov).copy()[None]).float()/255,
            cfg['structure_min_pixels'], cfg['structure_distance_radius'])
        path = folder / 'structure.npz'
        np.savez_compressed(path, target=target.numpy(), weight=weight.numpy())
        result['cached_structure'] = str(path)
        result['structure_sha256'] = sha256(path)
    atomic_json(meta, result)
    return result


def cache_hashes(row):
    hashes = {'cached_'+name: digest for name, digest in row['cached_sha256'].items()}
    hashes['fov_path'] = row['fov_sha256']
    if row.get('cached_structure'):
        hashes['cached_structure'] = row['structure_sha256']
    return hashes


def _map_cache(rows, root, cfg, stage):
    started = time.time()
    result = []
    with ThreadPoolExecutor(max_workers=cfg['prepare_workers']) as executor:
        for i, row in enumerate(executor.map(_cache, ((r, root, cfg) for r in rows)), 1):
            result.append(row)
            if i == 1 or i % 20 == 0 or i == len(rows):
                atomic_json(Path(root)/'prepare_progress.json', dict(stage=stage, step=i,
                            total=len(rows), elapsed=time.time()-started, updated_at=time.time(),
                            pid=os.getpid()))
    return result


def _fives_rows(cfg):
    result = []
    root = Path(cfg['fives_root'])
    for part, expected in [('train', 600), ('test', 200)]:
        images = sorted((root/part/'Original').glob('*.png'))
        masks = sorted((root/part/'Ground truth').glob('*.png'))
        if len(images) != expected or {p.name for p in images} != {p.name for p in masks}:
            raise ValueError(f'FIVES {part} 图片与标签不完整')
        for photo in images:
            result.append(dict(sample_id='fives_'+part+'_'+photo.stem, domain='fives',
                               official_split=part, split=part, category=photo.stem.rsplit('_',1)[1],
                               subject_id=None, subject_identity_verified=False,
                               image_path=str(photo.resolve()), label_key='gt_mask_path',
                               gt_mask_path=str((root/part/'Ground truth'/photo.name).resolve()),
                               coordinate_frame=FRAME, mock=False))
    return result


def _smoke_rows(root):
    """Tiny artificial 4-class fixtures, isolated by mock=True."""
    from data.suite_smoke import make_suite_fixture
    paths = make_suite_fixture(Path(root)/'_fixture')
    fives = []
    for part, per_class in [('train', 4), ('test', 1)]:
        for category in 'ADGN':
            for n in range(per_class):
                rng = np.random.default_rng(sum(map(ord, part+category))+n)
                image = rng.integers(30, 240, (40,40,3), dtype=np.uint8)
                yy, xx = np.indices((40,40)); mask = (((xx+n*3+yy//5) % 11) < 2)*255
                photo=Path(root)/'_fixture/fives'/part/(f'{category}{n}.png')
                label=photo.with_name(photo.stem+'_mask.png')
                save_image(photo, image); save_image(label, mask)
                fives.append(dict(sample_id=f'fives_{part}_{category}{n}', domain='fives',
                    official_split=part, split=part, category=category, coordinate_frame=FRAME,
                    subject_id=None, image_path=str(photo),gt_mask_path=str(label),
                    label_key='gt_mask_path',mock=True))
    drive=drive_rows(Path(paths['drive_root'])/'training',2026)
    stare=stare_rows(paths['stare_images'],paths['stare_masks'],Path(root)/'data')
    pool=[]
    kroot=Path(paths['kaggle_root'])
    for i,photo in enumerate(sorted((kroot/'part_01').glob('*.jpeg'))):
        pool.append(dict(sample_id='kaggle_'+photo.stem,domain='kaggle',split='train',
            image_path=str(photo),pseudo_mask_path=str(kroot/'part_01_分割'/(photo.stem+'_vessel_mask.png')),
            label_key='pseudo_mask_path',pseudo_status='accepted',mock=True,coordinate_frame=FRAME))
    return fives,drive,stare,pool


def prepare(cfg):
    root=Path(cfg['output_dir']); root.mkdir(parents=True, exist_ok=True)
    with RunLock(root/'.prepare.lock'):
        config_path=root/'config.json'
        if config_path.exists() and json.loads(config_path.read_text()) != cfg:
            raise ValueError('本目录已使用其他配置，请指定新的输出目录')
        atomic_json(config_path,cfg)
        ready=root/'data/prepared.json'
        if ready.is_file():
            data=json.loads(ready.read_text())
            if data['config_hash'] != fingerprint(cfg):
                raise ValueError('配置与已准备数据不一致')
            for path, previous in data['input_files'].items():
                if stamp(path) != previous:
                    raise ValueError(f'输入数据改变，请使用新的输出目录 {path}')
            if fingerprint(dict(paths={key:sha256(path) for key,path in data['paths'].items()})) != data['data_hash']:
                raise ValueError('训练或测试清单被改动，不能复用旧的数据指纹')
            return data
        if cfg['mock']:
            fives,drive,stare,pairs=_smoke_rows(root)
        else:
            fives=_fives_rows(cfg)
            drive=drive_rows(Path(cfg['drive_root'])/'training',cfg['seed'])
            stare=stare_rows(cfg['stare_images'],cfg['stare_masks'],root/'data')
            pairs=read_jsonl(cfg['accepted_manifest'])
            if not pairs or any(r.get('mock') or r.get('pseudo_status')!='accepted' or
                                r.get('gt_mask_path') for r in pairs):
                raise ValueError('Kaggle 必须是已有质检合格的真实原图与离线伪标签')
            pairs=[dict(r,sample_id='kaggle_'+r['sample_id'],domain='kaggle',
                        label_key='pseudo_mask_path') for r in pairs]
        external=[dict(r,split='test',official_split='test',domain=domain,label_key='gt_mask_path',
                       mock=cfg['mock']) for domain,rr in [('drive',drive),('stare',stare)] for r in rr]
        labeled=_map_cache(fives+external,root,cfg,'FIVES与外部测试数据')
        train=[r for r in labeled if r['domain']=='fives' and r['official_split']=='train']
        fives_test=[r for r in labeled if r['domain']=='fives' and r['official_split']=='test']
        subsets,val,order=subset_split(train,cfg['val_count'],cfg['counts'],cfg['split_seed'],cfg['seed'])
        # Compare source/validation images with held-out images using hashes only.
        held=[r for r in labeled if r['official_split']=='test']
        held_hashes={r['image_sha256'] for r in held}
        if any(r['image_sha256'] in held_hashes for r in train):
            raise ValueError('人工训练与测试集发现完全相同的图像')
        seen=set()
        for r in labeled:
            if r['sample_id'] in seen: raise ValueError('重复 sample_id')
            seen.add(r['sample_id'])
        refs=np.asarray([int(r['phash'],16) for r in labeled],np.uint64)
        index={r['image_sha256'] for r in labeled}
        # Previous QC hashes are usable only after _cache re-verifies source hashes.
        pool=_map_cache(pairs,root,cfg,'Kaggle原图、伪标签核验与训练缓存')
        accepted,checks,seen_hashes=[],[],set()
        for r in pool:
            distance=min((int(r['phash'],16)^int(p)).bit_count() for p in refs)
            reason='accepted'
            if r['image_sha256'] in index:reason='exact_labeled_duplicate'
            elif distance <= cfg['near_duplicate_distance']:reason='near_labeled_duplicate'
            elif r['image_sha256'] in seen_hashes:reason='duplicate_kaggle'
            seen_hashes.add(r['image_sha256'])
            checks.append(dict(sample_id=r['sample_id'],status=reason,nearest_hamming=distance))
            if reason=='accepted': accepted.append(r)
        if not accepted:raise ValueError('去重后无有效 Kaggle 配对')
        paths={}
        for key,rows in [('validation',val),('training_pool',order),('fives_test',fives_test),
                         ('drive_test',[r for r in labeled if r['domain']=='drive']),
                         ('stare_test',[r for r in labeled if r['domain']=='stare']),('kaggle',accepted)]:
            path=root/'data'/(key+'.jsonl');write_manifest(path,rows);paths[key]=str(path)
        for count,rows in subsets.items():
            path=root/'data'/('train_'+count+'.jsonl');write_manifest(path,rows);paths['train_'+count]=str(path)
        write_manifest(root/'data/kaggle_audit.jsonl',checks)
        files={}
        for r in labeled+pool:
            for value in r['input_stamps'].values():files[value['path']]=value
            for key in ['fov_path','cached_image','cached_mask','cached_fov','cached_structure']:
                if r.get(key): files[r[key]]=stamp(r[key])
        for path in paths.values():files[path]=stamp(path)
        if not cfg['mock']:
            for key in ['accepted_manifest','audit_manifest']: files[cfg[key]]=stamp(cfg[key])
        counts=dict(fives_train=len(train),validation=len(val),training_pool=len(order),
                    fives_test=len(fives_test),drive_test=len(drive),stare_test=len(stare),
                    kaggle_input=len(pairs),kaggle_accepted=len(accepted),
                    exclusions=dict(Counter(r['status'] for r in checks if r['status']!='accepted')))
        report=dict(config_hash=fingerprint(cfg),paths=paths,counts=counts,input_files=files,
                    data_hash=fingerprint(dict(paths={key:sha256(path) for key,path in paths.items()})),
                    patient_identity='FIVES files have no verified patient IDs; split by image and filename category',
                    preprocessing='bilinear RGB letterbox, nearest binary masks, original-coordinate FOV',
                    finished_at=time.time(),mock=cfg['mock'])
        atomic_json(root/'data/report.json',{k:v for k,v in report.items() if k!='input_files'})
        atomic_json(ready,report)
        return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    result=prepare(load_config(args.config,args.output_dir,args.smoke))
    print(json.dumps(result['counts'],ensure_ascii=False),flush=True)
