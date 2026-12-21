"""Import frozen FR-UNet deployment masks, optionally with separate probability maps."""
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image

from configuration import fingerprint, sha256
from data.fives_e6_e8 import DOMAINS, read, unique
from data.fives_four_methods import read_jsonl, save_image
from data.fundus_manifest import atomic_json
from training.evaluation import segmentation_metrics
from training.fives_four_methods import _native_masks
from training.fives_e6_e8 import restore_map, means
from training.suite_reports import write_csv


def mock_manifest(data, root):
    if not data['mock']:
        raise ValueError('禁止正式实验使用模拟教师')
    path = root/'_fixture'/'teacher.json'
    predictions = []
    for domain in DOMAINS:
        for row in read_jsonl(data['paths'][domain+'_test']):
            with Image.open(row['cached_image']) as im:
                prob = np.asarray(im.convert('L'), np.float32)/255
            dest = path.parent/(row['sample_id']+'.npy')
            np.save(dest, prob)
            save_image(dest.with_suffix('.png'), (prob >= .6).astype(np.uint8)*255)
            predictions.append(dict(sample_id=row['sample_id'], image_sha256=row['image_sha256'],
                                    mask=dest.with_suffix('.png').name, probability=dest.name,
                                    transform=row['transform']))
    atomic_json(path, dict(mock=True, protocol='mock', predictions=predictions))
    return path


def check_protocol(spec, mock):
    if spec.get('mock') is not mock:
        raise ValueError('教师模拟标记不一致')
    if mock and spec['protocol'] == 'mock':
        return
    if spec['protocol'] not in ('actual', 'replica'):
        raise ValueError('教师须区分真实部署和公开权重复现版')
    for key in ('weights_dataset', 'code_version', 'grayscale', 'normalization', 'size',
                'padding_crop', 'threshold', 'dti', 'tta', 'overlap_review', 'orchestration',
                'postprocessing', 'sample_check'):
        if spec.get(key) in (None, ''):
            raise ValueError(f'缺少教师来源或推理配置 {key}')
    if (spec.get('model') != 'FR-UNet' or spec['weights_dataset'] != 'CHASEDB1'
            or not re.fullmatch('[a-fA-F0-9]{64}', spec.get('weights_sha256', ''))):
        raise ValueError('须使用 FR-UNet CHASEDB1 权重并提供 SHA-256')
    if spec['protocol'] == 'actual' and spec.get('verified_actual') is not True:
        raise ValueError('未核实原调用流程，只能单列 replica')


def evaluate_teacher(root, data, manifest):
    spec = read(manifest)
    check_protocol(spec, data['mock'])
    predictions = unique(spec['predictions'])
    sets = {d: read_jsonl(data['paths'][d+'_test']) for d in DOMAINS}
    expected = unique([r for rows in sets.values() for r in rows])
    if predictions.keys() != expected.keys():
        raise ValueError(f'T ID 不匹配 {sorted(predictions.keys() ^ expected.keys())}')
    files = {}
    for sid, entry in predictions.items():
        if entry['image_sha256'] != expected[sid]['image_sha256']:
            raise ValueError(f'T 原图指纹错误 {sid}')
        for key in ('mask', 'probability'):
            if key == 'mask' or entry.get(key):
                path = (manifest.parent/entry[key]).resolve()
                files[str(path)] = sha256(path)
    freeze = dict(spec=spec, files=files, data_hash=data['data_hash'])
    folder = root/'teacher'
    dest = folder/'inference.json'
    if dest.exists() and read(dest) != freeze:
        raise ValueError('教师推理配置或预测已改变')
    atomic_json(dest, freeze)
    summaries = {}
    for domain, rows in sets.items():
        deployed, unified = [], []
        out = folder/domain
        for row in rows:
            sid = row['sample_id']
            entry = predictions[sid]
            with Image.open(manifest.parent/entry['mask']) as raw:
                if raw.mode not in ('L', 'P', '1') or raw.getexif().get(274, 1) != 1:
                    raise ValueError(f'T 掩膜通道或方向错误 {sid}')
                mask = np.asarray(raw.convert('L'))
            if not np.isin(mask, [0, 255]).all():
                raise ValueError(f'T 掩膜非二值 {sid}')
            pred = restore_map(mask, row, entry.get('transform'), True) > 0
            truth, valid = _native_masks(row['gt_mask_path'], row['fov_path'])
            metrics = segmentation_metrics(pred, truth, valid, .5, compute_auc=False)
            save_image(out/(sid+'.mask.png'), pred.astype(np.uint8)*255)
            if entry.get('probability'):
                prob = np.load(manifest.parent/entry['probability'], allow_pickle=False)
                if (prob.ndim != 2 or prob.dtype.kind != 'f' or not np.isfinite(prob).all()
                        or prob.min() < 0 or prob.max() > 1):
                    raise ValueError(f'T 概率图错误 {sid}')
                prob = restore_map(prob.astype(np.float32), row, entry.get('transform'))
                scores = segmentation_metrics(prob, truth, valid, .5)
                metrics.update(pr_auc=scores['pr_auc'], roc_auc=scores['roc_auc'])
                unified.append(dict(sample_id=sid, **scores))
            deployed.append(dict(sample_id=sid, **metrics))
        write_csv(out/'metrics.csv', deployed)
        if unified:
            if len(unified) != len(rows):
                raise ValueError(f'T 概率图不完整 {domain}')
            write_csv(out/'threshold_05.csv', unified)
        summaries[domain] = dict(deployed=means(deployed), unified=means(unified) if unified else None)
        atomic_json(out/'summary.json', summaries[domain])
    atomic_json(folder/'evaluation_result.json', dict(mock=data['mock'], data_hash=data['data_hash'],
                protocol=spec['protocol'], inference_hash=fingerprint(freeze),
                summaries=summaries, finished_at=time.time()))
