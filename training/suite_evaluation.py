"""Source-only validation and final target evaluation in native RGB coordinates."""
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from data.method_suite import read_aligned
from data.paired_pseudo import restore_probability, transform_info
from model.method_suite import SharedEncoderHeads, StructureAuxUNet, primary_logits
from pseudo_labels.quality import save_png
from training.evaluation import ratio, segmentation_metrics


THRESHOLD = 0.5
METRICS = ('dice', 'iou', 'cldice', 'precision', 'recall', 'specificity', 'accuracy',
           'roc_auc', 'pr_auc', 'mcc')


def _rgb_tensor(image, device):
    rgb = torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1)
    return rgb.unsqueeze(0).to(device).div_(255.)


def _predict(model, x):
    # Skip auxiliary branches entirely, including their normalization layers.
    if isinstance(model, SharedEncoderHeads):
        logits = model.shared(x)
    elif isinstance(model, StructureAuxUNet):
        logits = model.head(model.forward_features(x))
    else:
        logits = primary_logits(model(x))  # W-Net returns stage two as "logits".
    if logits.shape != (1, 1, *x.shape[-2:]):
        raise ValueError('Expected one segmentation logit for each input pixel')
    return logits[0, 0].float().sigmoid()


def _windows(length, size, stride):
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def _sliding_window(model, image, data, device):
    size, overlap = data['patch_size'], data['patch_overlap']
    if size < 2 or not 0 < overlap < 1:
        raise ValueError('Sliding windows require patch_size >= 2 and 0 < patch_overlap < 1')
    stride = min(size - 1, max(1, round(size * (1 - overlap))))
    width, height = image.size
    dw, dh = max(0, size - width), max(0, size - height)
    left, top = dw // 2, dh // 2
    if dw or dh:
        image = ImageOps.expand(image, (left, top, dw - left, dh - top))
    x = _rgb_tensor(image, device)
    prob = x.new_zeros(x.shape[-2:])
    counts = torch.zeros_like(prob)
    for y in _windows(image.height, size, stride):
        for x0 in _windows(image.width, size, stride):
            ys, xs = slice(y, y + size), slice(x0, x0 + size)
            prob[ys, xs] += _predict(model, x[..., ys, xs])
            counts[ys, xs] += 1
    return (prob / counts)[top:top + height, left:left + width].cpu().numpy()


def _full_image(model, image, data, device):
    size = data['full_image_size']
    info = transform_info(*image.size, size)
    resized = image.resize((info['width'], info['height']), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (size, size))
    canvas.paste(resized, (info['left'], info['top']))
    return restore_probability(_predict(model, _rgb_tensor(canvas, device)), info)


def _evaluate(model, rows, cfg, device, patch, split, folder=None):
    rows = list(rows)
    if not rows or any(row.get('split') != split for row in rows):
        raise ValueError(f'Expected non-empty {split} rows only')
    if len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate sample IDs in evaluation')
    predict = _sliding_window if patch else _full_image
    results = []
    was_training = model.training
    model.eval()
    try:
        for row in rows:
            with Image.open(row['image_path']) as raw:
                image = ImageOps.exif_transpose(raw).convert('RGB')
            if image.size != (row['width'], row['height']):
                raise ValueError(f"RGB size or orientation changed for {row['sample_id']}")
            prob = predict(model, image, cfg['data'], device)
            if not np.isfinite(prob).all():
                raise FloatingPointError(f"Non-finite prediction for {row['sample_id']}")
            truth = np.asarray(read_aligned(row, 'gt_mask_path')) > 0
            valid = np.asarray(read_aligned(row, 'fov_path')) > 0
            if split == 'val':
                # No ranking, topology calculations or plots during model selection.
                p, g = (prob >= THRESHOLD) & valid, truth & valid
                results.append(ratio(2 * (p & g).sum(), p.sum() + g.sum()))
            else:
                metrics = segmentation_metrics(prob, truth, valid, THRESHOLD)
                sid = row['sample_id']
                results.append(dict(sample_id=sid, **metrics))
                _save_outputs(folder, sid, image, prob, truth, valid)
    finally:
        model.train(was_training)
    return results


def _save_outputs(folder, sid, image, prob, truth, valid):
    pred = prob >= THRESHOLD
    save_png(folder / f'{sid}.mask.png', pred * 255)
    save_png(folder / f'{sid}.prob.png', np.rint(prob * 255))
    np.save(folder / f'{sid}.prob.npy', prob)
    overlay = np.array(image)
    errors = np.zeros_like(overlay)
    errors[pred & truth & valid] = [0, 255, 0]
    errors[~pred & truth & valid] = [255, 0, 0]
    errors[pred & ~truth & valid] = [0, 0, 255]
    overlay[pred & valid] = .5 * overlay[pred & valid] + [0, 127.5, 0]
    save_png(folder / f'{sid}.error.png', errors)
    save_png(folder / f'{sid}.overlay.png', overlay)


@torch.inference_mode()
def validate(model, rows, cfg, device, patch):
    """Mean per-image source validation Dice at the fixed threshold."""
    values = _evaluate(model, rows, cfg, device, patch, 'val')
    defined = [value for value in values if value is not None]
    if not defined:
        raise ValueError('No defined source validation Dice')
    return float(np.mean(defined))


@torch.inference_mode()
def test_student(model, rows, cfg, device, patch, folder):
    """Evaluate the selected student once in the target domain."""
    folder = Path(folder)
    results = _evaluate(model, rows, cfg, device, patch, 'test', folder)
    with (folder / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    means, counts = {}, {}
    for name in METRICS:
        values = [r[name] for r in results if r[name] is not None]
        means[name] = float(np.mean(values)) if values else None
        counts[name] = len(values)
    return dict(equal_image_mean=means, defined_samples=counts,
                threshold=THRESHOLD, total_samples=len(results))


test_student.__test__ = False  # Public API may be imported directly by pytest modules.
