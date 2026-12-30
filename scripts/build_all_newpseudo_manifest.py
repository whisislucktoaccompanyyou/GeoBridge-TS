#!/usr/bin/env python3
"""Create the immutable 7,701-pair manifest using 新分割_part_01..08."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=project / 'runs/fives_four_methods_20261220_newpseudo/data/kaggle.jsonl')
    parser.add_argument('--kaggle-root', type=Path, default=project.parent / 'kaggle(good)')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    root = args.kaggle_root.resolve()
    rows = [json.loads(line) for line in source.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if len(rows) != 7701:
        raise ValueError(f'固定 Kaggle 池应为 7701 对，实际为 {len(rows)}')
    result = []
    seen = set()
    for row in rows:
        image = Path(row['image_path'])
        part = image.parent.name
        if part not in {f'part_{i:02d}' for i in range(1, 9)}:
            raise ValueError(f'图像不在 part_01..08: {image}')
        mask_dir = root / ('新分割_' + part)
        mask = mask_dir / (image.stem + '.png')
        if not mask.is_file():
            raise FileNotFoundError(mask)
        with Image.open(image) as im:
            image_size = im.size
            if im.getexif().get(274, 1) in (5, 6, 7, 8):
                image_size = (im.size[1], im.size[0])
        with Image.open(mask) as im:
            if im.size != image_size or im.mode not in ('1', 'L', 'P') or im.getexif().get(274, 1) != 1:
                raise ValueError(f'标签尺寸/方向/模式错误: {mask}')
            gray = im.convert('L')
            if min(gray.getextrema()) < 0 or max(gray.getextrema()) > 255:
                raise ValueError(f'标签像素范围错误: {mask}')
        sid = image.stem
        if sid in seen:
            raise ValueError(f'重复图像 ID: {sid}')
        seen.add(sid)
        item = dict(row)
        item.update(sample_id=sid, pseudo_mask_path=str(mask), pseudo_sha256=digest(mask),
                    label_sha256=digest(mask), pseudo_source='local_import_new_all_parts',
                    pseudo_version='new_split_all_parts_' + digest(mask)[:16])
        for key in ('fov_path', 'fov_source', 'fov_sha256', 'transform_path', 'cached_image',
                    'cached_mask', 'cached_fov', 'cached_structure', 'cache_signature',
                    'input_stamps', 'cached_sha256', 'transform', 'structure_sha256'):
            item.pop(key, None)
        result.append(item)
    result.sort(key=lambda r: (Path(r['image_path']).parent.name, r['sample_id']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as stream:
        for item in result:
            stream.write(json.dumps(item, ensure_ascii=False) + '\n')
    report = args.output.with_name('all_newpseudo_manifest_report.json')
    report.write_text(json.dumps({
        'source_manifest': str(source), 'output_manifest': str(args.output),
        'fixed_total_pairs': len(result),
        'by_part': {f'part_{i:02d}': sum(Path(r['image_path']).parent.name == f'part_{i:02d}' for r in result) for i in range(1, 9)},
        'kaggle_root': str(root), 'source_sha256': digest(source),
        'generated_by': str(Path(__file__).resolve())
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'pairs': len(result), 'output': str(args.output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
