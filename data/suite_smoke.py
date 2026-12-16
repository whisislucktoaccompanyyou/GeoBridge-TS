"""Deterministic miniature DRIVE, STARE and Kaggle trees for CLI smoke runs."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def make_suite_fixture(root):
    """Write a 20 + 20 + 4 image fixture under a dedicated smoke directory."""
    root = Path(root).resolve()
    drive = root / 'DRIVE' / 'training'
    photos, labels = root / 'STARE' / 'images', root / 'STARE' / 'masks'
    kaggle = root / 'Kaggle'
    for folder in (drive / 'images', drive / '1st_manual', drive / 'mask',
                   photos, labels, kaggle / 'part_01', kaggle / 'part_01_分割'):
        folder.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026)
    size = (40, 36)
    fov = Image.new('L', size)
    ImageDraw.Draw(fov).ellipse((1, 1, 38, 34), fill=255)
    valid = np.asarray(fov) > 0
    for index in range(44):
        mask = Image.new('L', size)
        draw = ImageDraw.Draw(mask)
        x, y = map(int, rng.integers(14, 23, size=2))
        draw.line([(6, 17), (x, y), (31, 10)], fill=255, width=2)
        draw.line([(x, y), (27, 27)], fill=255, width=2)
        # Low-frequency RGB texture gives each miniature its own visual hash.
        texture = rng.integers(55, 190, (8, 8, 3), dtype=np.uint8)
        rgb = np.array(Image.fromarray(texture).resize(size, Image.Resampling.BILINEAR))
        rgb[..., 0] += 55
        rgb[np.asarray(mask) > 0] //= 2
        rgb[~valid] = 0
        image = Image.fromarray(rgb)
        if index < 20:
            sid = str(21 + index)
            image.save(drive / 'images' / f'{sid}_training.tif')
            mask.save(drive / '1st_manual' / f'{sid}_manual1.gif')
            fov.save(drive / 'mask' / f'{sid}_training_mask.gif')
        elif index < 40:
            sid = f'im{index - 19:04d}'
            image.save(photos / f'{sid}.ppm')
            mask.save(labels / f'{sid}.ah.ppm')
        else:
            sid = f'{index - 39}_left'
            image.save(kaggle / 'part_01' / f'{sid}.jpeg', quality=95)
            mask.save(kaggle / 'part_01_分割' / f'{sid}_vessel_mask.png')
    return dict(drive_root=str(drive.parent), stare_images=str(photos),
                stare_masks=str(labels), kaggle_root=str(kaggle))
