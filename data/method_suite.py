"""Data-safety helpers for the independent cross-domain method suite.

All image coordinates use the repository convention
``exif_transposed_original``. Target labels are carried as paths for the final
evaluation stage, while split construction and duplicate checks inspect only
target images.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

from configuration import fingerprint, sha256
from data.fundus_manifest import atomic_json, read_manifest, write_manifest, validate_splits
from pseudo_labels.quality import check_quality, save_png
from data.cross_dataset import assign_splits, stare_rows
from data.local_fundus import (FRAME, FOV_METHOD, OUTSIDE_TOLERANCE, drive_rows,
                               estimate_fov, kaggle_images)


GENERATED_FIELDS = ('generation_version', 'generation_metadata', 'source_sample_id', 'synthetic_sha256')


def make_cross_domain_rows(drive_root, stare_images, stare_masks, direction,
                           run_dir, seed):
    """Create the fixed 16/4 source and 20 target split for one direction.

    The target annotation path is retained for evaluation. Its mask pixels are
    never opened here. Per-image FOV masks are generated from fundus images,
    matching the existing project convention.
    """
    if direction not in ('drive_to_stare', 'stare_to_drive'):
        raise ValueError('direction must be drive_to_stare or stare_to_drive')
    drive = drive_rows(Path(drive_root) / 'training', seed, inspect_manual=False)
    stare = stare_rows(stare_images, stare_masks, run_dir, inspect_manual=False)
    if direction == 'drive_to_stare':
        source_domain, target_domain = 'drive', 'stare'
        source, target = drive, stare
    else:
        source_domain, target_domain = 'stare', 'drive'
        source, target = stare, drive
    source = assign_splits(source, seed, {'train': 16, 'val': 4})
    target = [dict(row, split='test') for row in target]
    rows = [dict(row, domain=source_domain) for row in source]
    rows.extend(dict(row, domain=target_domain) for row in target)
    validate_cross_domain_rows(rows, direction)
    validate_splits(rows)
    for row in rows:
        if not Path(row['gt_mask_path']).is_file():
            raise FileNotFoundError(row['gt_mask_path'])
        row['fov_sha256'] = sha256(row['fov_path'])
        if row['split'] != 'test':
            read_aligned(row, 'gt_mask_path')
            read_aligned(row, 'fov_path')
            row['manual_sha256'] = sha256(row['gt_mask_path'])
    return rows


def validate_cross_domain_rows(rows, direction):
    """Fail closed unless rows implement the requested 16/4/20 protocol."""
    if direction not in ('drive_to_stare', 'stare_to_drive'):
        raise ValueError('unknown cross-domain direction')
    source_domain, target_domain = direction.split('_to_')
    counts = Counter((row.get('domain'), row.get('split')) for row in rows)
    expected = {(source_domain, 'train'): 16, (source_domain, 'val'): 4,
                (target_domain, 'test'): 20}
    if {key: counts[key] for key in expected} != expected:
        raise ValueError(f'cross-domain split must be source 16/4 and target 20: {counts}')
    if any((domain, split) not in expected for domain, split in counts):
        raise ValueError('rows contain an unauthorized domain/split combination')
    ids, hashes = set(), {}
    for row in rows:
        if row.get('coordinate_frame') != FRAME:
            raise ValueError('all data must use exif_transposed_original coordinates')
        sid = row['sample_id']
        if sid in ids:
            raise ValueError(f'duplicate sample id: {sid}')
        ids.add(sid)
        digest = row['image_sha256']
        previous = hashes.get(digest)
        if previous is not None:
            raise ValueError(f'exact image duplicate across the experiment: {sid}')
        hashes[digest] = sid
        if row['split'] in ('train', 'val') and not row.get('gt_mask_path'):
            raise ValueError(f'source {row["split"]} row lacks manual annotation: {sid}')
        if row['split'] == 'test' and not row.get('gt_mask_path'):
            raise ValueError(f'target test row lacks final-evaluation annotation: {sid}')
    return True


def read_aligned(row, key):
    with Image.open(row[key]) as im:
        if im.size != (row['width'], row['height']) or im.getexif().get(274, 1) != 1:
            raise ValueError(f"{row['sample_id']} {key} 尺寸或方向不匹配")
        if im.mode == 'RGB' and key == 'gt_mask_path':
            channels = np.asarray(im)
            if not (channels == channels[:, :, :1]).all():
                raise ValueError('彩色人工标注未指定前景规则')
        elif im.mode not in ('1', 'L', 'P'):
            raise ValueError(f'{key} 必须单通道')
        plane = im.convert('L')
    if key != 'label_weight_path' and not np.isin(np.asarray(plane), [0, 255]).all():
        raise ValueError(f'{key} 应为 0/255 二值图')
    if key == 'fov_path' and not plane.getbbox():
        raise ValueError('空 FOV')
    return plane


def _perceptual_hash(image):
    image = image.convert('L').resize((32, 32), Image.Resampling.LANCZOS)
    coeff = dctn(np.asarray(image, np.float32), norm='ortho')[:8, :8].ravel()
    return int.from_bytes(np.packbits(coeff > np.median(coeff[1:])), 'big')


def _reference_index(rows):
    index = {}
    for row in rows:
        with Image.open(row['image_path']) as raw:
            rgb = ImageOps.exif_transpose(raw).convert('RGB')
        index[row['image_sha256']] = (row['sample_id'], _perceptual_hash(rgb))
    return index


def _inputs(paths, parts, need_x, need_p):
    """X-only experiments never depend on which pseudo masks passed QC."""
    root = Path(paths['kaggle_root'] or '.')
    images, paired = {}, {}
    if need_x and paths['kaggle_input_manifest']:
        # Legacy input.jsonl may also list labeled DRIVE rows. Remove them
        # before opening any files, especially when DRIVE is held out.
        manifest = Path(paths['kaggle_input_manifest'])
        for line in manifest.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('gt_mask_path') or row.get('split') != 'train':
                continue
            sid = row['sample_id']
            if (row.get('mock') or row.get('coordinate_frame') != FRAME or sid in images
                    or not row.get('image_sha256') or any(k in row for k in GENERATED_FIELDS)):
                raise ValueError(f'无效的 Kaggle 原图清单行 {sid}')
            images[sid] = dict(row, image_path=str((root / row['image_path']).resolve()))
    if need_p and paths['kaggle_pseudo_manifest']:
        rows = read_manifest(paths['kaggle_pseudo_manifest'], root)
        for row in rows:
            if (row.get('gt_mask_path') or row['split'] != 'train' or not row.get('pseudo_mask_path')
                    or any(k in row for k in GENERATED_FIELDS)):
                raise ValueError('Kaggle accepted 清单只能包含训练用 X/P')
            paired[row['sample_id']] = row
    if (need_x and not paths['kaggle_input_manifest']) or (need_p and not paths['kaggle_pseudo_manifest']):
        if not paths['kaggle_root']:
            raise ValueError('请设置 kaggle_root 或对应的 Kaggle 原图/accepted 清单')
        if need_p and not paths['kaggle_pseudo_manifest']:
            for photo, mask in kaggle_images(root, parts):
                paired[photo.stem] = dict(image_path=str(photo), pseudo_mask_path=str(mask),
                                           pseudo_source='local_import')
        if need_x and not paths['kaggle_input_manifest']:
            for part in parts:
                photos = sorted((root / part).glob('*.jpeg'))
                if not photos:
                    raise FileNotFoundError(f'缺少 Kaggle 原图 {root / part}/*.jpeg')
                for photo in photos:
                    if photo.stem in images:
                        raise ValueError(f'Kaggle 原图标识重复 {photo.stem}')
                    images[photo.stem] = dict(image_path=str(photo))
    if need_x and not images:
        raise ValueError('没有可用的 Kaggle 训练原图')
    if need_x and set(paired) - set(images):
        raise ValueError('X/P 清单中的图像未出现在原图清单')
    # A change in JSONL row order must not change either sampler or its pool digest.
    selected = images if need_x else paired
    return {sid: selected[sid] for sid in sorted(selected)}, paired


def audit_kaggle(cfg, references, folder, need_x, need_p):
    """Scan once per launch. Deduplicate X first, then separately validate P."""
    folder = Path(folder)
    data = cfg['data']
    images, pairs = _inputs(cfg['paths'], data['kaggle_parts'], need_x, need_p)
    index = _reference_index(references)
    seen, originals, accepted, checks = set(), [], [], []
    started = time.time()
    for i, (sid, entry) in enumerate(images.items(), 1):
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', sid):
            raise ValueError(f'无效 Kaggle ID {sid}')
        path = Path(entry['image_path'])
        check = dict(sample_id=sid, image_path=str(path))
        checks.append(check)
        try:
            digest = sha256(path)
            check['image_sha256'] = digest
            if entry.get('image_sha256', digest) != digest:
                raise ValueError('原图 SHA256 改变')
            if digest in index:
                check.update(status='exact_target_test_duplicate', matched=index[digest][0])
                continue
            if digest in seen:
                check.update(status='duplicate_kaggle_image')
                continue
            with Image.open(path) as raw:
                rgb = ImageOps.exif_transpose(raw).convert('RGB')
            phash = _perceptual_hash(rgb)
            distance, match = min(((phash ^ other).bit_count(), name) for name, other in index.values())
            check.update(phash=f'{phash:016x}', nearest_hamming=distance, matched=match)
            if distance <= data['near_duplicate_distance']:
                check.update(status='near_target_test_duplicate')
                continue
            width, height = rgb.size
            if (entry.get('width', width), entry.get('height', height)) != rgb.size:
                raise ValueError('原图 EXIF 方向与清单不匹配')
            x = dict(sample_id=sid, image_path=str(path), image_sha256=digest,
                     subject_id=entry.get('subject_id', 'kaggle_'+sid.rsplit('_', 1)[0]),
                     coordinate_frame=FRAME, width=width, height=height, split='train',
                     mock=cfg['mock'])
            originals.append(x)
            seen.add(digest)
            if not need_p:
                check.update(status='image_only')
                continue
            pair = pairs.get(sid)
            if not pair or not Path(pair['pseudo_mask_path']).is_file():
                check.update(status='missing_mask')
                continue
            if (pair.get('image_sha256', digest) != digest or
                    Path(pair['image_path']).resolve() != path.resolve() or
                    pair.get('subject_id', x['subject_id']) != x['subject_id']):
                raise ValueError('X 与 P 的原图或受试者不匹配')
            fov_path = folder / 'fov' / (digest + '.png')
            save_png(fov_path, estimate_fov(rgb))
            mask_path = pair['pseudo_mask_path']
            row = dict(pair, **x, fov_path=str(fov_path), fov_source=FOV_METHOD,
                       fov_sha256=sha256(fov_path), pseudo_sha256=sha256(mask_path))
            mask = np.asarray(read_aligned(row, 'pseudo_mask_path'))
            status, qc = check_quality(mask, row, cfg['quality'], outside_tolerance=OUTSIDE_TOLERANCE)
            check.update(status=status, pseudo_sha256=row['pseudo_sha256'], **qc)
            if status != 'accepted':
                continue
            if row.get('label_weight_path'):
                read_aligned(row, 'label_weight_path')
                row['weight_sha256'] = sha256(row['label_weight_path'])
            if 'transform_path' not in row:
                meta = folder / 'pseudo_import' / (sid+'.json')
                atomic_json(meta, dict(row, quality=qc))
                row.update(transform_path=str(meta), pseudo_version=fingerprint(check))
            accepted.append(dict(row, pseudo_status='accepted'))
        except (ValueError, OSError) as exc:
            check.update(status='rejected', error=str(exc))
        finally:
            if i == 1 or i % 25 == 0 or i == len(images):
                atomic_json(folder / 'progress.json', dict(stage='kaggle_audit', step=i,
                            total=len(images), started_at=started, updated_at=time.time(),
                            elapsed=time.time()-started))
            if i % 250 == 0:
                print(f'Kaggle QC {i}/{len(images)}', flush=True)
    report = dict(scanned=len(images), originals=len(originals), accepted=len(accepted),
                  statuses=dict(Counter(item['status'] for item in checks)),
                  references=len(index), hash='SHA256 + 64-bit DCT pHash',
                  max_hamming=data['near_duplicate_distance'], pseudo_checked=need_p)
    write_manifest(folder/'audit.jsonl', checks)
    write_manifest(folder/'images.jsonl', originals)
    write_manifest(folder/'accepted.jsonl', accepted)
    atomic_json(folder/'report.json', report)
    if (need_p and not accepted) or (need_x and not originals):
        raise ValueError(f'去重和质检后 Kaggle 数据不足，详见 {folder / "audit.jsonl"}')
    return originals, accepted, report


def validate_method_sources(source_train, source_val, target_test,
                            kaggle_rows=(), allow_pseudo=False):
    """Validate role separation before a method-specific training loop starts."""
    train_ids = {row['sample_id'] for row in source_train}
    val_ids = {row['sample_id'] for row in source_val}
    test_ids = {row['sample_id'] for row in target_test}
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError('source train, source val and target test sample ids overlap')
    if any(row.get('split') != 'train' or not row.get('gt_mask_path') for row in source_train):
        raise ValueError('segmentation training accepts source training rows with manual labels only')
    if any(row.get('split') != 'val' or not row.get('gt_mask_path') for row in source_val):
        raise ValueError('checkpoint selection accepts source validation rows only')
    if any(row.get('split') != 'test' for row in target_test):
        raise ValueError('target evaluation rows must be marked test')
    if not allow_pseudo and kaggle_rows:
        raise ValueError('this stage does not allow Kaggle pseudo-label rows')
    if allow_pseudo and any(row.get('split') != 'train' or
                            row.get('pseudo_status') != 'accepted' or
                            not row.get('pseudo_mask_path') for row in kaggle_rows):
        raise ValueError('Kaggle pretraining requires accepted X/P training pairs')
    target_hashes = {row.get('image_sha256') for row in target_test}
    for row in source_train + source_val + list(kaggle_rows):
        digest = row.get('image_sha256')
        if digest and digest in target_hashes:
            raise ValueError('a target test image cannot enter training or validation')
    return True
