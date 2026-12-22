"""Read-only 222 inputs, fresh caches and morphology-based E7 sampling."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import re
import time

import numpy as np
from PIL import Image
import scipy
from scipy.ndimage import label
import skimage
from skimage.morphology import skeletonize

from configuration import fingerprint, sha256
from data.fundus_manifest import atomic_json, write_manifest
from data.fives_four_methods import (PROJECT, _cache, _smoke_rows, read_jsonl, save_image,
                                     subset_split)
from data.local_fundus import FRAME
from pseudo_labels.jobs import RunLock

DOMAINS = ('fives', 'drive', 'stare')
METHODS = ('E6', 'E7', 'E8')
FEATURES = dict(foreground_fraction='foreground / FOV',
                skeleton_density='skeleton / FOV',
                area_per_skeleton='foreground / skeleton',
                tiny_fraction='foreground in 8-connected components <8 px / foreground')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_config(path=None, output=None, smoke=False):
    cfg = read(path or PROJECT/'config/fives_e6_e8.json')
    for key in ('history_dir', 'fallback_manifest', 'e7_fixed_manifest', 'output_dir'):
        if cfg.get(key):
            cfg[key] = str((PROJECT/Path(cfg[key]).expanduser()).resolve())
    root = Path(output or cfg['output_dir']).expanduser().resolve()
    cfg['mock'] = smoke
    if smoke:
        root = root/'smoke'
        cfg.update(counts=[4, 8], seeds=[2026], image_size=32, base_channels=2, depth=2,
                   primary_count=4, val_count=4, pretrain_steps=16, pretrain_validate_every=10,
                   finetune_steps=2, validate_every=1, checkpoint_every=2, e7_old_count=2,
                   human_controls=[4, 8], bootstrap_replicates=100, review_count=1,
                   case_count=1, fit_count=2, near_duplicate_distance=0, e7_fixed_manifest=None)
    for source in (Path(cfg['history_dir']).parent, Path(cfg['fallback_manifest']).parent.parent):
        if root.is_relative_to(source):
            raise ValueError('历史目录只读')
    cfg['output_dir'] = str(root)
    counts = cfg['counts']
    if (not counts or sorted(set(counts)) != counts or not set(cfg['human_controls']) <= set(counts)
            or len(set(cfg['human_controls'])) != len(cfg['human_controls'])
            or (not smoke and (counts != [4, 16, 64, 580] or cfg['val_count'] != 20))
            or cfg['primary_count'] not in counts[:-1] or cfg['primary_method'] not in METHODS):
        raise ValueError('人工档位或主分析配置无效')
    if not cfg['seeds'] or len(set(cfg['seeds'])) != len(cfg['seeds']):
        raise ValueError('seeds 必须非空且无重复')
    if any(type(s) != int or not 0 <= s < 2**32 for s in cfg['seeds']):
        raise ValueError('训练种子必须为 0 到 2**32-1 的整数')
    if not 0 <= cfg['noninferiority_margin'] < 1 or not 0 < cfg['absolute_target'] < 1:
        raise ValueError('非劣效界值或绝对目标超出范围')
    for key in ('pretrain_steps', 'finetune_steps', 'pretrain_validate_every', 'validate_every',
                'checkpoint_every', 'e7_old_count', 'bootstrap_replicates', 'prepare_workers',
                'metrics_workers', 'review_count', 'fit_count', 'case_count', 'trace_steps'):
        if type(cfg[key]) != int or cfg[key] < 1:
            raise ValueError(f'{key} 必须为正整数')
    if cfg['image_size'] % 2**cfg['depth'] or cfg['pretrain_steps'] < 3*((2 if smoke else 920)+cfg['e7_old_count']):
        raise ValueError('画布尺寸错误或预算不足三轮')
    return cfg


def unique(rows, key='sample_id'):
    index = {}
    for row in rows:
        if row[key] in index:
            raise ValueError(f'重复 {key} {row[key]}')
        index[row[key]] = row
    return index


def canonical(row):
    photo = Path(row['image_path'])
    sid = re.sub(r'^(kaggle_)+', '', row['sample_id'])
    if sid != photo.stem or not re.fullmatch(r'part_0[1-8]', photo.parent.name):
        raise ValueError(f'原图 ID 或分片错误 {photo}')
    new = photo.parent.name == 'part_01'
    if (row.get('pseudo_status') != 'accepted' or row.get('gt_mask_path')
            or new != (row.get('pseudo_source') == 'local_import_new_part_01')
            or (new and Path(row['pseudo_mask_path']).stem != sid)
            or row.get('label_sha256') != row['pseudo_sha256']):
        raise ValueError(f'替换记录或标签指纹错误 {sid}')
    return dict(row, sample_id='kaggle_'+sid, part=photo.parent.name, domain='kaggle',
                label_key='pseudo_mask_path', split='train')


def history(cfg, sources):
    folder = Path(cfg['history_dir'])

    def manifest(path):
        sources.add(path)
        return read_jsonl(path)

    primary = folder/'kaggle.jsonl'
    replaced = folder/'kaggle_replaced.jsonl'
    report = folder/'report.json'
    if primary.is_file() and report.is_file():
        sources.add(report)
        meta = read(report)
        if meta['mock'] or meta['counts']['kaggle_accepted'] != 7701:
            raise ValueError('222 report.json 与固定池不符')
        files = {k: folder/Path(v).name for k, v in meta['paths'].items()}
        if files.get('kaggle') != primary or fingerprint(dict(paths={
                k: sha256(p) for k, p in files.items()})) != meta['data_hash']:
            raise ValueError('222 清单与 report.json 哈希不一致')
        sources.update(files.values())
        pool = [canonical(r) for r in manifest(primary)]
        if replaced.exists():
            reference = unique(canonical(r) for r in manifest(replaced))
            if len(reference) != len(pool) or any(
                    r[k] != reference[r['sample_id']][k] for r in pool
                    for k in ('image_sha256', 'pseudo_sha256', 'part')):
                raise ValueError('222 与替换清单不一致')
    else:
        pool = [canonical(r) for r in manifest(replaced)]
        original = unique(manifest(Path(cfg['fallback_manifest'])), 'image_sha256')
        if len(original) != 7701:
            raise ValueError('原始固定池数量错误')
        for r in pool:
            old = original[r['image_sha256']]
            if (old['image_path'] != r['image_path'] or old['sample_id'] != r['sample_id']
                    or (r['part'] != 'part_01' and old['pseudo_sha256'] != r['pseudo_sha256'])):
                raise ValueError(f'历史清单映射不符 {r["sample_id"]}')
    if len(pool) != 7701 or sum(r['part'] == 'part_01' for r in pool) != 920:
        raise ValueError('固定池必须含 920 对新标签和 6781 对旧标签')
    human = []
    for key, n in [('training_pool', 580), ('validation', 20), ('fives_test', 200),
                   ('drive_test', 20), ('stare_test', 20)]:
        rows = manifest(folder/(key+'.jsonl'))
        domain = key.split('_')[0] if key.endswith('_test') else 'fives'
        split = 'test' if key.endswith('_test') else 'val' if key == 'validation' else 'train'
        if len(rows) != n or any(r['domain'] != domain or r['split'] != split or
                r['official_split'] != ('test' if split == 'test' else 'train') or
                r['label_key'] != 'gt_mask_path' for r in rows):
            raise ValueError(f'历史人工清单不符合协议 {key}')
        human.extend(rows)
    # Verify historical IDs independently of training and resampling seeds.
    subsets, val, _ = subset_split(human[:600], 20, cfg['counts'], 2026, 2026)
    def signatures(rows):
        cols = ('sample_id', 'image_sha256', 'label_sha256', 'fov_sha256')
        return [tuple(r[k] for k in cols) for r in rows]

    for key, expected in [('validation', val), *(('train_'+k, v) for k, v in subsets.items())]:
        if signatures(manifest(folder/(key+'.jsonl'))) != signatures(expected):
            raise ValueError(f'人工划分与 222 不一致 {key}')
    return human, pool


def fixture(root):
    fives, drive, stare, pool = _smoke_rows(root)
    # The legacy fixture's category seeds collide. Keep all mock images distinct.
    for i, r in enumerate(fives):
        with Image.open(r['image_path']) as im:
            rgb = im.copy()
        rgb.putpixel((0, 0), (i, 0, 0))
        save_image(r['image_path'], rgb)
    external = [dict(r, split='test', official_split='test', domain=d,
                     label_key='gt_mask_path', mock=True)
                for d, rows in [('drive', drive[:2]), ('stare', stare[:2])] for r in rows]
    # Distinct artificial candidates, including a non-square image in each domain.
    for i, r in enumerate(pool):
        r['part'] = 'part_01' if i < 2 else f'part_0{i}'
    for i, r in enumerate(pool[2:4]):
        photo = root/'_fixture'/r['part']/f'old_{i}.png'
        with Image.open(r['image_path']) as im:
            save_image(photo, im.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        mask = photo.with_name(f'mask_{i}.png')
        with Image.open(r['pseudo_mask_path']) as im:
            save_image(mask, im.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        pool.append(dict(r, sample_id=f'kaggle_old_{i}', image_path=str(photo),
                         pseudo_mask_path=str(mask)))
    return fives+external, pool


def features(row):
    with Image.open(row['cached_mask']) as im, Image.open(row['cached_fov']) as fov:
        valid = np.asarray(fov) > 0
        fg = (np.asarray(im) > 0) & valid
    area, field = int(fg.sum()), int(valid.sum())
    if not field or not area:
        raise ValueError('空视野或空前景')
    length = int(skeletonize(fg).sum())
    components, _ = label(fg, structure=np.ones((3, 3)))
    sizes = np.bincount(components.ravel())[1:]
    return [area/field, length/field, area/length, int(sizes[sizes < 8].sum())/area]


def select_e7(reference, candidates, k, fixed=None):
    if len(candidates) < k:
        raise ValueError(f'E7 有效候选 {len(candidates)}，缺口 {k-len(candidates)}')
    matrix = np.array([r['features'] for r in reference])
    q1, med, q3 = np.percentile(matrix, [25, 50, 75], axis=0)
    iqr = q3-q1
    active = iqr > 0
    if not active.any():
        raise ValueError('参照特征四分位距均为零，筛选不可用')
    groups = Counter(r['part'] for r in candidates)
    quota, remainder = {}, {}
    for part, n in groups.items():
        quota[part], remainder[part] = divmod(n*k, len(candidates))
    for part in sorted(groups, key=lambda p: (-remainder[p], p))[:k-sum(quota.values())]:
        quota[part] += 1
    by_id = unique(candidates)
    if fixed is not None:
        ids = set(unique(fixed))
        if len(ids) != k or not ids <= by_id.keys():
            raise ValueError('E7 固定清单数量或 ID 错误')
        for item in fixed:
            row = by_id[item['sample_id']]
            if any(item.get(key, row[key]) != row[key] for key in ('image_sha256', 'label_sha256')):
                raise ValueError('E7 固定清单指纹不匹配')
    for r in candidates:
        r['score'] = float(np.mean(np.abs(r['features']-med)[active]/iqr[active]))
    selected = []
    for part in sorted(groups):
        ranked = sorted((r for r in candidates if r['part'] == part),
                        key=lambda r: (r['score'], r['sample_id']))
        for i, row in enumerate(ranked, 1):
            keep = i <= quota[part] if fixed is None else row['sample_id'] in ids
            row.update(rank=i, selected=keep, reason=('fixed' if fixed is not None else 'quota')
                       + ('_selected' if keep else '_excluded'))
            if keep:
                selected.append(row)
    return selected, dict(features=FEATURES, median=med.tolist(), iqr=iqr.tolist(),
                          scipy=scipy.__version__, skimage=skimage.__version__, numpy=np.__version__,
                          skeleton='skimage.morphology.skeletonize', valid=dict(groups),
                          proportional_quota=quota, selected=dict(Counter(r['part'] for r in selected)))


def blind_review(folder, groups, cfg):
    rng = random.Random(cfg['review_seed'])
    samples = [(group, r) for group, rows in groups.items()
               for r in rng.sample(rows, min(len(rows), cfg['review_count']))]
    rng.shuffle(samples)
    key = []
    for i, (group, row) in enumerate(samples):
        code = f'{i+1:03}'
        with Image.open(row['cached_image']) as im, Image.open(row['cached_mask']) as mask:
            overlay = Image.composite(Image.blend(im, Image.new('RGB', im.size, 'lime'), .5), im, mask)
            size = im.width
            crop = (size*3//8, size*3//8, size*5//8, size*5//8)
            sheet = Image.new('RGB', (size*3, size))
            for j, panel in enumerate((im, overlay, overlay.crop(crop).resize(im.size))):
                sheet.paste(panel, (size*j, 0))
            save_image(folder/'blind'/(code+'.png'), sheet)
        key.append(dict(code=code, group=group, sample_id=row['sample_id']))
    write_manifest(folder/'review_key.jsonl', key)


def verify(prepared, cfg):
    if (prepared['config_hash'] != fingerprint(cfg) or prepared['mock'] != cfg['mock']
            or fingerprint(prepared['files']) != prepared['data_hash']
            or any(prepared['files'].get(p) != prepared['source_hashes'].get(p)
                   for p in prepared['paths'].values())):
        raise ValueError('配置或模拟标记不一致')
    for path, digest in prepared['files'].items():
        if not Path(path).is_file() or sha256(path) != digest:
            raise ValueError(f'清单、数据或缓存已改变，请使用新目录 {path}')


def prepare(cfg):
    from data.fives_four_methods import cache_hashes
    root = Path(cfg['output_dir'])
    folder = root/'data'
    with RunLock(root/'.prepare.lock'):
        config = root/'config.json'
        if config.exists() and read(config) != cfg:
            raise ValueError('运行目录已绑定其他配置')
        ready = folder/'prepared.json'
        if ready.exists():
            prior = read(ready)
            verify(prior, cfg)
            if read(folder/'report.json') != {k: v for k, v in prior.items() if k != 'files'}:
                raise ValueError('数据报告与预检记录不一致')
            return prior
        atomic_json(config, cfg)
        sources = set()
        human, pool = fixture(root) if cfg['mock'] else history(cfg, sources)
        unique(human+pool)
        for row in human+pool:
            if not cfg['mock'] and (not row.get('image_sha256') or not row.get('label_sha256')
                                    or (row.get('fov_path') and not row.get('fov_sha256'))):
                raise ValueError(f'缺少源数据指纹 {row["sample_id"]}')
            if (not re.fullmatch(r'[A-Za-z0-9_-]+', row['sample_id'])
                    or row.get('coordinate_frame') != FRAME or bool(row.get('mock')) != cfg['mock']):
                raise ValueError(f'ID、坐标系或模拟标志错误 {row["sample_id"]}')
            for k in ('cached_image', 'cached_mask', 'cached_fov', 'cached_structure',
                      'input_stamps', 'cached_sha256', 'cache_signature', 'transform', 'structure_sha256'):
                row.pop(k, None)
        started = time.time()
        files = {}
        audit = []
        def cache(row):
            try:
                record = _cache((row, root, dict(cfg, verify_cache_hashes=True)))
                if row.get('label_sha256', record['label_sha256']) != record['label_sha256']:
                    raise ValueError('人工标签指纹不匹配')
                if row['domain'] == 'kaggle':
                    record['features'] = features(record)
                return record
            except (OSError, ValueError) as exc:
                if row.get('part', 'part_01') == 'part_01':
                    raise
                return dict(sample_id=row['sample_id'], part=row['part'], reason=str(exc),
                            selected=False, score=None, rank=None, features=None)

        def records(rows, stage):
            for i, row in enumerate(workers.map(cache, rows), 1):
                if i == 1 or i % 20 == 0 or i == len(rows):
                    atomic_json(root/'prepare_progress.json', dict(stage=stage, step=i, total=len(rows),
                                elapsed=time.time()-started, updated_at=time.time(), pid=os.getpid()))
                if 'input_stamps' in row:
                    files.update({s['path']: s['sha256'] for s in row['input_stamps'].values()})
                    files.update({row[k]: digest for k, digest in cache_hashes(row).items()})
                yield row

        with ThreadPoolExecutor(max_workers=cfg['prepare_workers']) as workers:
            labeled = list(records(human, 'human'))
            # FIVES contains repeated original-image bytes with distinct manual
            # masks in the frozen historical split. Keep both labeled records
            # for protocol compatibility, while still rejecting duplicate IDs.
            unique(labeled, 'sample_id')
            seen = {row['image_sha256'] for row in labeled}
            refs = [int(r['phash'], 16) for r in labeled]
            new, old = [], []
            ordered = sorted(pool, key=lambda r: r['part'] != 'part_01')
            for row in records(ordered, 'Kaggle'):
                if row['features'] is None:
                    audit.append(row)
                    continue
                phash = int(row['phash'], 16)
                distance = min((phash ^ ref).bit_count() for ref in refs)
                row['nearest_hamming'] = distance
                if row['image_sha256'] in seen or distance <= cfg['near_duplicate_distance']:
                    if row['part'] == 'part_01':
                        raise ValueError(f'新标签池重复或与人工集重合 {row["sample_id"]}')
                    row.update(reason='duplicate_or_near_labeled', selected=False, score=None, rank=None)
                else:
                    seen.add(row['image_sha256'])
                    if row['part'] == 'part_01':
                        new.append(row)
                        row.update(selected=True, reason='reference', score=None, rank=None)
                    else:
                        old.append(row)
                audit.append(row)

        fixed = None
        if cfg.get('e7_fixed_manifest'):
            sources.add(Path(cfg['e7_fixed_manifest']))
            fixed = read_jsonl(cfg['e7_fixed_manifest'])
        try:
            chosen, stats = select_e7(new, old, cfg['e7_old_count'], fixed)
        finally:
            keys = ('sample_id', 'image_sha256', 'label_sha256', 'part', 'features', 'score',
                    'nearest_hamming', 'rank', 'selected', 'reason')
            write_manifest(folder/'selection.jsonl', [{k: r.get(k) for k in keys} for r in audit])
        stats['excluded_reasons'] = dict(Counter(r['reason'] for r in audit if not r['selected']))
        atomic_json(folder/'selection.json', stats)
        sources.update([folder/'selection.json', folder/'selection.jsonl'])
        blind_review(folder, dict(new=new, selected=chosen, excluded=[r for r in old if not r['selected']]), cfg)
        train = [r for r in labeled if r['official_split'] == 'train']
        if {r['category'] for r in train} != set('ADGN'):
            raise ValueError('FIVES 类别不完整')
        subsets, val, order = subset_split(train, cfg['val_count'], cfg['counts'],
                                           cfg['split_seed'], cfg['sample_seed'])
        datasets = dict(E6=new, E7=new+chosen, E8=new, training_pool=order, validation=val,
                        fit=random.Random(cfg['review_seed']).sample(new, min(len(new), cfg['fit_count'])))
        datasets.update({'train_'+n: rows for n, rows in subsets.items()})
        for d in DOMAINS:
            datasets[d+'_test'] = [r for r in labeled if r['domain'] == d and r['official_split'] == 'test']
        paths = {}
        for name, rows in datasets.items():
            path = folder/(name+'.jsonl')
            write_manifest(path, rows)
            sources.add(path)
            paths[name] = str(path)
        files.update({str(p): sha256(p) for p in sources})
        report = dict(config_hash=fingerprint(cfg), data_hash=fingerprint(files), paths=paths,
                      counts={k: len(v) for k, v in datasets.items()}, mock=cfg['mock'],
                      pool_hashes={k: files[paths[k]] for k in METHODS},
                      source_hashes={str(p): files[str(p)] for p in sources},
                      patient_identity='按图配对，仅在患者 ID 经核验时按患者重抽样',
                      preprocessing='bilinear RGB, nearest masks and FOV, native-coordinate scoring')
        atomic_json(folder/'report.json', report)
        report['files'] = files
        atomic_json(ready, report)
        return report
