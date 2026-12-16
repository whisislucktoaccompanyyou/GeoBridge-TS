"""Prepare paired Kaggle pseudo-labels and the local DRIVE split."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes, label

from configuration import fingerprint, sha256
from data.fundus_manifest import atomic_json, write_manifest
from pseudo_labels.quality import check_quality, save_png


FOV_METHOD = 'largest_component_max_rgb_gt_12_close_3_fill_dilate_4_at_640'
OUTSIDE_TOLERANCE = .02
FRAME = 'exif_transposed_original'


def kaggle_images(root, parts=('part_01', 'part_02', 'part_03')):
    root = Path(root)
    images = []
    for part in parts:
        image_dir = root/part
        candidates = [root/(part+suffix) for suffix in ('_分割', '_分割_')]
        directories = [path for path in candidates if path.is_dir()]
        if not image_dir.is_dir() or not directories:
            raise FileNotFoundError(f'找不到 Kaggle 原图或分割目录 {image_dir}')
        if len(directories) != 1:
            raise ValueError(f'{part} 有多个分割目录，请保留唯一的数据来源')
        vessel_dir = directories[0]
        photos = sorted(image_dir.glob('*.jpeg'))
        if not photos:
            raise ValueError(f'{image_dir} 没有 JPEG 原图')
        images.extend((p, vessel_dir/(p.stem+'_vessel_mask.png')) for p in photos)
    if len({image.stem for image, _ in images}) != len(images):
        raise ValueError('Kaggle 批次中有重复的原图标识')
    return images


def estimate_fov(image):
    thumb = ImageOps.contain(image, (640, 640), Image.Resampling.BILINEAR)
    bright = np.asarray(thumb).max(axis=2) > 12
    padded = np.pad(bright, 4, mode='edge')
    closed = binary_closing(padded, iterations=3)[4:-4, 4:-4]
    components, count = label(closed)
    if not count:
        raise ValueError('无法从原图找到有效眼底视野')
    largest = np.bincount(components.ravel())[1:].argmax()+1
    valid = binary_fill_holes(components == largest)
    padded = np.pad(valid, 4, mode='edge')
    expanded = binary_dilation(padded, iterations=4)[4:-4, 4:-4]
    mask = Image.fromarray(expanded.astype(np.uint8)*255)
    return np.asarray(mask.resize(image.size, Image.Resampling.NEAREST))


def kaggle_row(item, run, quality):
    image_path, vessel_path = item
    sid = image_path.stem
    fov_path = run/'fov'/f'{sid}_fov.png'
    try:
        with Image.open(image_path) as im:
            rgb = ImageOps.exif_transpose(im).convert('RGB')
        width, height = rgb.size
        fov = estimate_fov(rgb)
    except (OSError, ValueError) as exc:
        return None, None, dict(sample_id=sid, status='invalid_image', reasons=[str(exc)])
    save_png(fov_path, fov)
    row = dict(sample_id=sid, subject_id='kaggle_'+sid.rsplit('_', 1)[0], split='train',
               image_path=str(image_path), width=width, height=height,
               image_sha256=sha256(image_path), coordinate_frame=FRAME, fov_path=str(fov_path),
               fov_source=FOV_METHOD, mock=False)
    if not vessel_path.is_file():
        return row, None, dict(sample_id=sid, status='missing_mask')
    try:
        with Image.open(vessel_path) as im:
            if im.mode not in ('1', 'L', 'P') or im.getexif().get(274, 1) != 1:
                raise ValueError('血管掩膜必须为单通道，且尺寸方向应与原图对齐')
            mask = np.asarray(im.convert('L'))
        status, qc = check_quality(mask, row, quality, outside_tolerance=OUTSIDE_TOLERANCE)
    except (OSError, ValueError) as exc:
        status, qc = 'rejected', dict(reasons=[str(exc)])
    entry = dict(sample_id=sid, status=status, fov_fraction=float((fov > 0).mean()), **qc)
    if status != 'accepted':
        return row, None, entry
    metadata = run/'pseudo_import'/f'{sid}.json'
    mask_sha = sha256(vessel_path)
    atomic_json(metadata, dict(source='local_import', original_id=sid, image_path=str(image_path),
                               mask_path=str(vessel_path), mask_sha256=mask_sha,
                               image_sha256=row['image_sha256'], coordinate_frame=FRAME,
                               width=width, height=height, fov_method=FOV_METHOD,
                               outside_tolerance=OUTSIDE_TOLERANCE, quality=qc))
    accepted = dict(row, pseudo_status='accepted', pseudo_source='local_import',
                    pseudo_version=fingerprint(dict(mask=mask_sha, source='local_import')),
                    pseudo_mask_path=str(vessel_path), pseudo_sha256=mask_sha, transform_path=str(metadata))
    return row, accepted, entry


def drive_rows(root, seed, *, inspect_manual=True):
    paths = sorted((root/'images').glob('*_training.tif'))
    if len(paths) != 20:
        raise ValueError(f'需要 DRIVE 官方训练集的 20 张完整原图，实际找到 {len(paths)} 张')
    split_order = np.random.default_rng(seed).permutation(len(paths))
    splits = {int(index): split for indices, split in
              ((split_order[:12], 'train'), (split_order[12:16], 'val'), (split_order[16:], 'test'))
              for index in indices}
    rows = []
    for index, path in enumerate(paths):
        sid = path.stem.split('_')[0]
        manual, fov = root/'1st_manual'/f'{sid}_manual1.gif', root/'mask'/f'{sid}_training_mask.gif'
        with Image.open(path) as im, Image.open(fov) as v:
            width, height = ImageOps.exif_transpose(im).size
            if v.size != (width, height):
                raise ValueError(f'DRIVE {sid} 的原图、人工掩膜和 FOV 尺寸不一致')
        if inspect_manual:
            with Image.open(manual) as m:
                if m.size != (width, height):
                    raise ValueError(f'DRIVE {sid} 的原图、人工掩膜和 FOV 尺寸不一致')
        rows.append(dict(sample_id='drive_'+sid, subject_id='drive_'+sid, split=splits[index],
                         image_path=str(path), width=width, height=height, image_sha256=sha256(path),
                         coordinate_frame=FRAME, gt_mask_path=str(manual), annotation_source='DRIVE_1st_manual',
                         fov_path=str(fov), mock=False))
    return rows


def prepare_local_data(cfg, inputs, drive, workers, progress):
    run = Path(cfg['paths']['run_dir'])
    report = run/'import_report.json'
    if report.is_file():
        return json.loads(report.read_text(encoding='utf-8'))
    original = drive_rows(drive, cfg['seed'])
    accepted, checks = [], []
    prepare = partial(kaggle_row, run=run, quality=cfg['quality'])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (row, paired, result) in enumerate(pool.map(prepare, inputs), 1):
            if row is not None:
                original.append(row)
            checks.append(result)
            if paired is not None:
                accepted.append(paired)
            progress(i, len(inputs))
    if not accepted:
        raise ValueError('没有通过数据检查的 Kaggle 配对')
    write_manifest(cfg['paths']['input_manifest'], original)
    write_manifest(cfg['paths']['accepted_manifest'], accepted)
    write_manifest(run/'mask_qc.jsonl', checks)
    result = dict(kaggle=len(inputs), accepted=len(accepted),
                  missing_mask=sum(r['status'] == 'missing_mask' for r in checks),
                  needs_review=sum(r['status'] in ('rejected', 'needs_review') for r in checks),
                  invalid_image=sum(r['status'] == 'invalid_image' for r in checks),
                  drive=dict(train=12, val=4, test=4))
    atomic_json(report, result)
    return result
