#!/usr/bin/env python3
"""Audit offline FR-UNet probability files for the fixed Kaggle pool."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, default=Path('runs/fives_e10_e15_20261222_all_new/data/kaggle_all_new.jsonl'))
    p.add_argument('--kaggle-root', type=Path, default=Path('../kaggle(good)'))
    args = p.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    missing, invalid = [], []
    counts = {}
    for row in rows:
        image = Path(row['image_path'])
        path = args.kaggle_root / 'FR_UNet_probabilities' / image.parent.name / (image.stem + '.npy')
        counts[image.parent.name] = counts.get(image.parent.name, 0) + 1
        if not path.is_file():
            missing.append(str(path)); continue
        try:
            with Image.open(image) as im:
                shape = (im.height, im.width)
            arr = np.load(path, allow_pickle=False)
            if arr.ndim != 2 or arr.shape != shape or arr.dtype.kind != 'f' or not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1:
                invalid.append({'path': str(path), 'shape': list(arr.shape), 'expected': list(shape),
                                'dtype': str(arr.dtype), 'min': float(arr.min()), 'max': float(arr.max())})
        except Exception as exc:
            invalid.append({'path': str(path), 'error': repr(exc)})
    result = {'pairs': len(rows), 'by_part': counts, 'missing': missing, 'invalid': invalid,
              'complete': not missing and not invalid}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if missing or invalid:
        raise SystemExit(2)


if __name__ == '__main__': main()
