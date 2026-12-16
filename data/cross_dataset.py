"""Labeled DRIVE/STARE rows and reproducible source-only validation splits."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from configuration import sha256
from data.local_fundus import FRAME, FOV_METHOD, drive_rows, estimate_fov
from pseudo_labels.quality import save_png


def stare_rows(images, masks, run, *, inspect_manual=True):
    paths = sorted(Path(masks).glob('*.ah.ppm'))
    if len(paths) != 20:
        raise ValueError(f'STARE AH 标注应为 20 张，实际 {len(paths)}')
    rows = []
    for mask in paths:
        sid = mask.name.removesuffix('.ah.ppm')
        photo = Path(images)/(sid+'.ppm')
        with Image.open(photo) as image:
            rgb = ImageOps.exif_transpose(image).convert('RGB')
            if inspect_manual:
                with Image.open(mask) as manual:
                    if rgb.size != manual.size:
                        raise ValueError(f'STARE {sid} 原图与人工标注尺寸不匹配')
            width, height = rgb.size
            fov = Path(run)/'stare_fov'/(sid+'.png')
            save_png(fov, estimate_fov(rgb))
        rows.append(dict(sample_id='stare_'+sid, subject_id='stare_'+sid,
                         split='train', image_path=str(photo.resolve()),
                         gt_mask_path=str(mask.resolve()), annotation_source='STARE_AH',
                         fov_path=str(fov.resolve()), fov_source=FOV_METHOD,
                         width=width, height=height, image_sha256=sha256(photo),
                         coordinate_frame=FRAME, mock=False))
    return rows


def assign_splits(rows, seed, counts):
    order = np.random.default_rng(seed).permutation(len(rows))
    if sum(counts.values()) != len(rows):
        raise ValueError('划分数量与标注数量不符')
    start = 0
    result = [dict(row) for row in rows]
    for split, count in counts.items():
        for index in order[start:start+count]:
            result[int(index)]['split'] = split
        start += count
    return result


def labeled_rows(experiment, drive, stare_images, stare_masks, run, seed):
    drive = drive_rows(Path(drive)/'training', seed)
    stare = stare_rows(stare_images, stare_masks, run)
    if experiment == 'drive_to_stare':
        drive = assign_splits(drive, seed, dict(train=16, val=4))
        stare = [dict(row, split='test') for row in stare]
    elif experiment == 'stare_to_drive':
        stare = assign_splits(stare, seed, dict(train=16, val=4))
        drive = [dict(row, split='test') for row in drive]
    else:
        drive = assign_splits(drive, seed, dict(train=12, val=4, test=4))
        stare = assign_splits(stare, seed, dict(train=12, val=4, test=4))
    return drive+stare
