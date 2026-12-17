"""Coordinate-preserving RGB input pipeline for the method suite."""
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.ndimage import binary_erosion, distance_transform_edt, label
from skimage.morphology import skeletonize

from data.fundus_manifest import atomic_json
from data.method_suite import read_aligned
from data.paired_pseudo import letterbox, transform_info


def read_rgb(row):
    with Image.open(row['image_path']) as raw:
        image = ImageOps.exif_transpose(raw).convert('RGB')
    if image.size != (row['width'], row['height']):
        raise ValueError(f"原图方向或尺寸变化 {row['sample_id']}")
    return image


def style_library(rows, path):
    """Kaggle RGB moments only. No mask, label selection or spatial warp."""
    library = []
    started = time.time()
    for row in rows:
        im = read_rgb(row)
        im.thumbnail((256, 256), Image.Resampling.BILINEAR)
        rgb = np.asarray(im, dtype=np.float32) / 255.
        pixels = rgb[rgb.max(-1) > 12 / 255.]
        if not len(pixels):
            raise ValueError(f"无法提取风格 {row['sample_id']}")
        library.append(dict(sample_id=row['sample_id'], image_sha256=row['image_sha256'],
                            mean=pixels.mean(0).tolist(), std=pixels.std(0).tolist()))
        if len(library) == 1 or len(library) % 25 == 0 or len(library) == len(rows):
            atomic_json(Path(path).with_name('style_progress.json'), dict(
                stage='style_library', step=len(library), total=len(rows),
                started_at=started, updated_at=time.time(), elapsed=time.time()-started))
    atomic_json(Path(path), library)
    return library


def apply_style(image, valid, style, strength):
    weight = valid.expand_as(image)
    n = valid.sum().clamp_min(1)
    mean = (image * weight).sum((-2, -1), keepdim=True) / n
    var = ((image - mean).square() * weight).sum((-2, -1), keepdim=True) / n
    std = var.sqrt().clamp_min(.025)
    target_mean = image.new_tensor(style['mean'])[:, None, None]
    target_std = image.new_tensor(style['std'])[:, None, None].clamp_min(.025)
    matched = ((image - mean) * (target_std / std) + target_mean).clamp(0, 1)
    return torch.lerp(image, matched, weight * strength)


def channel_gamma(image, rng, bounds):
    exponents = image.new_tensor([rng.uniform(*bounds) for _ in range(3)])
    return image.pow(exponents[:, None, None])


def sample(row, cfg, rng, *, label_key=None, patch=False):
    """One aligned random D4 transform for X, mask, FOV and optional confidence.

    With label_key=None this is image-only SSL and no mask or FOV is opened.
    """
    if row['split'] != 'train':
        raise ValueError('只能采样训练图像')
    image = read_rgb(row)
    planes = {}
    if label_key:
        planes['mask'] = read_aligned(row, label_key)
        planes['valid'] = read_aligned(row, 'fov_path')
        if label_key == 'pseudo_mask_path' and row.get('label_weight_path'):
            planes['confidence'] = read_aligned(row, 'label_weight_path')
    if patch:
        p = cfg['data']['patch_size']
        width, height = image.size
        # PIL pads crops beyond the image with zeros in every plane, including FOV.
        max_x, max_y = max(0, width-p), max(0, height-p)
        left, top = rng.randint(0, max_x), rng.randint(0, max_y)
        if rng.random() < .5:
            ys, xs = np.nonzero(np.asarray(planes['mask']) & np.asarray(planes['valid']))
            if len(ys):
                index = rng.randrange(len(ys))
                left = min(max(int(xs[index])-p//2, 0), max_x)
                top = min(max(int(ys[index])-p//2, 0), max_y)
        box = (left, top, left+p, top+p)
        image = image.crop(box)
        planes = {key: value.crop(box) for key, value in planes.items()}
    else:
        size = cfg['data']['full_image_size']
        info = transform_info(*image.size, size)
        canvas = Image.new('RGB', (size, size))
        scaled = image.resize((info['width'], info['height']), Image.Resampling.BILINEAR)
        canvas.paste(scaled, (info['left'], info['top']))
        image = canvas
        planes = {key: letterbox(value, info, nearest=True) for key, value in planes.items()}
    turns, flip = rng.randrange(4), rng.randrange(2)

    def tensor(plane):
        arr = np.rot90(np.asarray(plane), turns)
        if flip:
            arr = np.flip(arr, 1)
        if arr.ndim == 2:
            arr = arr[..., None]
        return torch.from_numpy(arr.transpose(2, 0, 1).copy()).float().div_(255)

    return dict(image=tensor(image), **{key: tensor(value) for key, value in planes.items()})


def structure_targets(mask, valid, min_pixels, radius):
    """Derive skeleton and normalized inner distance; discard tiny components.

    Input is 1xHxW on CPU. Binary P has no calibrated uncertainty, so weight
    background less, downweight edges and ignore unreliable fragments.
    """
    inside = valid[0].numpy() > .5
    positive = (mask[0].numpy() > .5) & inside
    components, _ = label(positive, structure=np.ones((3, 3)))
    trusted = positive & (np.bincount(components.ravel())[components] >= min_pixels)
    skeleton = skeletonize(trusted)
    distance = np.clip(distance_transform_edt(trusted) / radius, 0, 1)
    reliability = np.full(inside.shape, .15, np.float32)
    reliability[trusted] = .4
    reliability[binary_erosion(trusted)] = .8
    reliability[skeleton] = .8
    reliability[~inside | (positive & ~trusted)] = 0
    if not trusted.any():
        reliability.fill(0)
    targets = np.stack((skeleton, distance)).astype(np.float32)
    return torch.from_numpy(targets), torch.from_numpy(reliability[None])
