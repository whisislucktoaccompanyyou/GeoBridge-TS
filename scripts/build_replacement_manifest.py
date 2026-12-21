#!/usr/bin/env python3
"""Build a fixed-size Kaggle manifest with the improved part_01 masks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path,
                   default=project / 'runs/fives_four_methods_20261217/data/kaggle.jsonl')
    p.add_argument('--new-mask-dir', type=Path,
                   default=project.parent / 'kaggle(good)/新分割_part_01')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    source = args.source.resolve()
    new_dir = args.new_mask_dir.resolve()
    output = args.output.resolve()
    rows = [json.loads(line) for line in source.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if len(rows) != 7701:
        raise ValueError(f'上一轮固定 Kaggle 池应为 7701 对，实际为 {len(rows)}')
    part01 = [r for r in rows if Path(r['image_path']).parent.name == 'part_01']
    if len(part01) != 920:
        raise ValueError(f'上一轮 part_01 应为 920 对，实际为 {len(part01)}')
    files = {p.stem: p for p in new_dir.glob('*.png') if p.is_file()}
    if len(files) != 1000:
        raise ValueError(f'新分割_part_01 应有 1000 张 PNG，实际为 {len(files)}')
    missing = []
    changed = []
    for row in rows:
        image = Path(row['image_path'])
        if image.parent.name != 'part_01':
            continue
        mask = files.get(image.stem)
        if mask is None:
            missing.append(image.stem)
            continue
        with Image.open(image) as im:
            size = im.size
            if im.getexif().get(274, 1) in (5, 6, 7, 8):
                size = (size[1], size[0])
        with Image.open(mask) as im:
            if im.size != size:
                raise ValueError(f'尺寸不匹配 {image.name}: 原图 {size}, 新标签 {im.size}')
            if im.mode not in ('1', 'L', 'P') or im.getexif().get(274, 1) != 1:
                raise ValueError(f'新标签不是单通道且方向正常的掩膜 {mask}')
            lo, hi = im.convert('L').getextrema()
            if lo < 0 or hi > 255:
                raise ValueError(f'新标签像素范围异常 {mask}: {lo}..{hi}')
        row['pseudo_mask_path'] = str(mask)
        row['pseudo_sha256'] = sha256(mask)
        row['label_sha256'] = row['pseudo_sha256']
        row['pseudo_source'] = 'local_import_new_part_01'
        row['pseudo_version'] = 'new_split_part_01_' + row['pseudo_sha256'][:16]
        for key in ('fov_path', 'fov_source', 'fov_sha256', 'transform_path', 'cached_image',
                    'cached_mask', 'cached_fov', 'cached_structure', 'cache_signature',
                    'input_stamps', 'cached_sha256', 'transform', 'structure_sha256'):
            row.pop(key, None)
        changed.append(image.stem)
    if missing:
        raise ValueError(f'新分割缺少上一轮 part_01 图像对应标签 {missing[:10]}，共 {len(missing)} 张')
    if len(changed) != 920:
        raise ValueError(f'应替换 920 张 part_01 标签，实际替换 {len(changed)} 张')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    report = output.with_name('replacement_manifest_report.json')
    report.write_text(json.dumps({
        'source_manifest': str(source), 'output_manifest': str(output),
        'fixed_total_pairs': len(rows), 'part01_replaced': len(changed),
        'part02_to_part08_retained': len(rows) - len(changed),
        'new_directory_files': len(files), 'new_mask_directory': str(new_dir),
        'source_hash': sha256(source), 'generated_by': str(Path(__file__).resolve())
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'fixed_total_pairs': len(rows), 'part01_replaced': len(changed),
                      'part02_to_part08_retained': len(rows)-len(changed),
                      'output': str(output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
