#!/usr/bin/env python3
"""Select complete circular fundus fields and link image/mask pairs for review."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import binary_closing, binary_fill_holes, label
from skimage.measure import EllipseModel, find_contours

from data.fundus_manifest import atomic_json
from data.local_fundus import kaggle_images


METHOD = dict(thumbnail_size=640, foreground_rgb_threshold=18, minimum_clearance_pixels=2,
              maximum_axis_ratio=1.12, maximum_radial_error_p95=.05,
              minimum_ellipse_area_fraction=.94, minimum_field_fraction=.15)


def classify(rgb):
    bright = np.asarray(rgb).max(axis=2) > METHOD['foreground_rgb_threshold']
    padded = np.pad(bright, 2, mode='edge')
    closed = binary_closing(padded, iterations=2)[2:-2, 2:-2]
    components, count = label(closed)
    if not count:
        return dict(category='review', reason='no_field_detected')
    largest = 1+np.bincount(components.ravel())[1:].argmax()
    field = binary_fill_holes(components == largest)
    ys, xs = np.nonzero(field)
    height, width = field.shape
    clearance = min(xs.min(), ys.min(), width-1-xs.max(), height-1-ys.max())
    edge_fraction = max(field[0].mean(), field[-1].mean(), field[:, 0].mean(), field[:, -1].mean())
    measurements = dict(clearance_pixels=int(clearance), edge_fraction=float(edge_fraction),
                        field_fraction=float(field.mean()))
    if edge_fraction > .02:
        return dict(category='excluded', reason='field_cut_by_image_edge', **measurements)
    contour = max(find_contours(np.pad(field, 1), .5), key=len)
    points = contour[:, ::-1]-1
    ellipse = EllipseModel()
    if not ellipse.estimate(points):
        return dict(category='review', reason='ellipse_fit_failed', **measurements)
    cx, cy, a, b, angle = ellipse.params
    cosine, sine = np.cos(angle), np.sin(angle)
    delta = points-np.array([cx, cy])
    u = delta[:, 0]*cosine+delta[:, 1]*sine
    v = -delta[:, 0]*sine+delta[:, 1]*cosine
    radial_error = np.quantile(np.abs(np.sqrt((u/a)**2+(v/b)**2)-1), .95)
    axis_ratio = max(a, b)/min(a, b)
    area_fraction = field.sum()/(np.pi*a*b)
    measurements.update(axis_ratio=float(axis_ratio), radial_error_p95=float(radial_error),
                        ellipse_area_fraction=float(area_fraction))
    if (clearance >= METHOD['minimum_clearance_pixels'] and
            axis_ratio <= METHOD['maximum_axis_ratio'] and
            radial_error <= METHOD['maximum_radial_error_p95'] and
            area_fraction >= METHOD['minimum_ellipse_area_fraction'] and
            field.mean() >= METHOD['minimum_field_fraction']):
        return dict(category='complete', reason='complete_circular_field', **measurements)
    if axis_ratio > METHOD['maximum_axis_ratio']:
        return dict(category='excluded', reason='non_circular_field', **measurements)
    return dict(category='review', reason='borderline_field_or_irregular_boundary', **measurements)


def inspect(item):
    image, mask = item
    thumbnail = Image.new('RGB', (180, 136), 'black')
    try:
        with Image.open(image) as source:
            original_size = source.size
            if source.getexif().get(274, 1) in (5, 6, 7, 8):
                original_size = original_size[::-1]
            # JPEG decoder downsampling makes this independent of full-resolution training imports.
            source.draft('RGB', (640, 640))
            rgb = ImageOps.exif_transpose(source).convert('RGB')
            rgb.thumbnail((640, 640), Image.Resampling.LANCZOS)
        result = classify(rgb)
        thumbnail = ImageOps.pad(rgb, thumbnail.size, color='black')
        mask_status = 'missing'
        if mask.is_file():
            with Image.open(mask) as manual:
                mask_status = 'paired' if manual.size == original_size else 'size_mismatch'
    except (OSError, ValueError) as error:
        result = dict(category='review', reason='image_or_mask_read_error', error=str(error))
        mask_status = 'invalid'
    return dict(sample_id=image.stem, part=image.parent.name, image_path=str(image.resolve()),
                mask_path=str(mask.resolve()), mask_status=mask_status, **result), thumbnail


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() and target.resolve() == source:
        return
    if target.exists() or target.is_symlink():
        raise FileExistsError(f'筛选输出位置已被其他文件占用 {target}')
    target.symlink_to(source)


def run(args):
    root, output = args.kaggle_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output/'selection.json').exists():
        raise FileExistsError('筛选结果已存在，请指定新 --output，避免混合不同筛选版本')
    inputs = kaggle_images(root)
    rows, previews = [], {key: [] for key in ('complete', 'excluded', 'review')}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, (row, thumb) in enumerate(pool.map(inspect, inputs), 1):
            rows.append(row)
            category = row['category']
            # Representative thumbnails at regular intervals, including the first cases.
            if len(previews[category]) < 64:
                previews[category].append((row, thumb))
            image = Path(row['image_path'])
            link(image, output/category/row['part']/image.name)
            mask = Path(row['mask_path'])
            if mask.is_file():
                link(mask, output/category/(row['part']+'_分割')/mask.name)
            if index % 100 == 0 or index == len(inputs):
                print(f'筛选 {index}/{len(inputs)} {dict(Counter(r["category"] for r in rows))}', flush=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output/'screening.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for category, entries in previews.items():
        if not entries:
            continue
        sheet = Image.new('RGB', (8*192, ((len(entries)+7)//8)*164), '#171d24')
        draw = ImageDraw.Draw(sheet)
        for index, (row, thumb) in enumerate(entries):
            x, y = (index % 8)*192, (index//8)*164
            sheet.paste(thumb, (x+6, y+2))
            draw.text((x+6, y+140), row['sample_id'], fill='white')
        sheet.save(output/(category+'_preview.jpg'), quality=90)
    summary = dict(kaggle_root=str(root), total=len(rows),
                   categories=dict(Counter(row['category'] for row in rows)), method=METHOD,
                   complete_sample_ids=[row['sample_id'] for row in rows if row['category'] == 'complete'],
                   complete_mask_status=dict(Counter(row['mask_status'] for row in rows if row['category'] == 'complete')),
                   note='Automatic geometric selection. Borderline cases are placed in review. Links preserve original files.')
    atomic_json(output/'selection.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'complete_sample_ids'}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kaggle-root', type=Path, default=PROJECT.parent/'kaggle(good)')
    parser.add_argument('--output', type=Path, default=PROJECT/'runs/geobridge_ts/cross_20261202/round_screening')
    parser.add_argument('--workers', type=int, default=4)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
