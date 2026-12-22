"""Reproduce ten part_01 masks or continue part_02 through part_08."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image

from kaggle_part01 import ROOT, SHA256, WEIGHTS, load_model, prep, predict, restore

sys.path.insert(0, str(ROOT))
from configuration import sha256
from data.fundus_manifest import atomic_json
from pseudo_labels.jobs import RunLock
from training.suite_reports import write_csv


def photos(base, part):
    files = sorted(p for p in (base/part).iterdir()
                   if p.is_file() and p.suffix.lower() in ('.jpeg', '.jpg', '.png'))
    if not files or len({p.stem.lower() for p in files}) != len(files):
        raise ValueError(f'分片为空或存在重名 {part}')
    return files


def infer(net, photo):
    frame, geometry = prep(photo)
    return restore(predict(net, frame), geometry)


def check(net, base, reference, dest, protocol):
    results = []
    dest.mkdir(parents=True, exist_ok=True)
    files = random.Random(20261217).sample(photos(base, 'part_01'), 10)
    for photo in files:
        _, mask = infer(net, photo)
        with Image.open(reference/(photo.stem+'.png')) as raw:
            old = np.asarray(raw.convert('L'))
        if old.shape != mask.shape or not np.isin(old, [0, 255]).all():
            raise ValueError(f'参考图尺寸或像素异常 {photo}')
        a, b = old > 0, mask > 0
        denom = int(a.sum()+b.sum())
        dice = 2*int((a & b).sum())/denom if denom else None
        results.append(dict(image=photo.name, agreement=dice, old_pixels=int(a.sum()),
                            new_pixels=int(b.sum()), changed=int((a != b).sum())))
        # Full resolution overlay: white overlap, red old only, blue new only.
        Image.fromarray(np.stack((old, old & mask, mask), axis=-1)).save(dest/(photo.stem+'.png'))
    write_csv(dest/'agreement.csv', results)
    atomic_json(dest/'check.json', dict(protocol=protocol, reference=str(reference), results=results))
    print(json.dumps(results, ensure_ascii=False, indent=2))


def one(net, photo, mask_path, prob_path, meta_path, protocol):
    original_hash = sha256(photo)
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding='utf-8'))
        if old['protocol'] != protocol or old['original_hash'] != original_hash:
            raise ValueError('输入或生成版本变化，保留旧结果并检查')
        if (mask_path.is_file() and prob_path.is_file() and sha256(mask_path) == old['mask_hash']
                and sha256(prob_path) == old['prob_hash']):
            return old['ratio'], True
        raise ValueError('已有结果不完整或校验失败，需先隔离损坏文件与对应记录')
    if mask_path.exists() or prob_path.exists():
        raise FileExistsError('存在未登记结果，保留文件并检查')
    prob, mask = infer(net, photo)
    if mask.shape != prob.shape or prob.min() < 0 or prob.max() > 1:
        raise ValueError('概率尺寸或范围错误')
    tmp_mask, tmp_prob = [p.with_name(p.name+'.partial') for p in (mask_path, prob_path)]
    ok, encoded = cv2.imencode('.png', mask, [cv2.IMWRITE_PNG_COMPRESSION, 2,
                              cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_RLE])
    if not ok:
        raise ValueError('PNG 编码失败')
    tmp_mask.write_bytes(encoded.tobytes())
    if not np.array_equal(cv2.imdecode(np.fromfile(tmp_mask, np.uint8), -1), mask):
        raise ValueError('PNG 回读失败')
    with tmp_prob.open('wb') as stream:
        np.save(stream, prob.astype(protocol['dtype']))
    ratio = cv2.countNonZero(mask)/mask.size
    # A committed record lets resume finish either rename after a crash.
    record = dict(protocol=protocol, original_hash=original_hash, ratio=ratio,
                  mask_hash=sha256(tmp_mask), prob_hash=sha256(tmp_prob))
    atomic_json(meta_path, record)
    tmp_prob.replace(prob_path)
    tmp_mask.replace(mask_path)
    return ratio, False


def batch(net, base, dest, protocol, parts):
    groups = {f'part_{p:02}': photos(base, f'part_{p:02}') for p in parts}
    total = sum(map(len, groups.values()))
    begin = time.monotonic()
    count = failed = 0
    summaries = []
    for part, files in groups.items():
        masks = base/('新分割_'+part)
        probs = base/'FR_UNet_probabilities'/part
        audit = dest/part
        for folder in (masks, probs, audit):
            folder.mkdir(parents=True, exist_ok=True)
        records = []
        start = time.monotonic()
        for i, f in enumerate(files, 1):
            png, npy, meta = masks/(f.stem+'.png'), probs/(f.stem+'.npy'), audit/(f.stem+'.json')
            entry = dict(image=str(f), mask=str(png), probability=str(npy), ratio=None,
                         empty=False, unusual=False, mismatch=False, skipped=False, error='')
            try:
                if meta.exists():
                    saved = json.loads(meta.read_text(encoding='utf-8'))
                    for path, k in ((png, 'mask_hash'), (npy, 'prob_hash')):
                        tmp = path.with_name(path.name+'.partial')
                        if not path.exists() and tmp.exists() and sha256(tmp) == saved[k]:
                            tmp.replace(path)
                ratio, skipped = one(net, f, png, npy, meta, protocol)
                with Image.open(f) as im, Image.open(png) as mask:
                    entry['mismatch'] = mask.size != im.size
                if entry['mismatch']:
                    raise ValueError('掩膜尺寸错误')
                entry.update(ratio=ratio, skipped=skipped, empty=ratio == 0, unusual=not .003 <= ratio <= .18)
            except Exception as exc:
                entry['error'] = repr(exc)
                failed += 1
                print(f, repr(exc), flush=True)
            entry['missing'] = not png.is_file()
            entry['missing_probability'] = not npy.is_file()
            records.append(entry)
            count += 1
            elapsed = time.monotonic()-begin
            eta = round(elapsed/count*(total-count))
            finish = datetime.now(timezone(timedelta(hours=8)))+timedelta(seconds=eta)
            status = dict(part=part, index=i, part_total=len(files), processed=count, total=total,
                          failed=failed, seconds_per_image=elapsed/count, eta_seconds=eta,
                          finish_beijing=finish.isoformat(timespec='seconds'))
            atomic_json(dest/'progress.json', status)
            if i == 1 or i % 50 == 0 or i == len(files):
                print(status, flush=True)
                write_csv(audit/'images.csv', records)
        errors = sum(bool(r['error']) for r in records)
        summaries.append(dict(part=part, total=len(files), success=len(files)-errors, failed=errors,
                              **{k: sum(r[k] for r in records) for k in
                                 ('empty','unusual','mismatch','missing','missing_probability','skipped')},
                              seconds=time.monotonic()-start, weights=SHA256, weight_file=str(WEIGHTS)))
        write_csv(dest/(part+'.csv'), [summaries[-1]])
    totals = {k: sum(row[k] for row in summaries) for k in (
        'total','success','failed','empty','unusual','mismatch','missing','missing_probability','skipped')}
    atomic_json(dest/'last_run.json', dict(protocol=protocol, parts=summaries, totals=totals,
                                           seconds=time.monotonic()-begin))
    if failed:
        raise SystemExit(f'{failed} 张失败，见各分片 images.csv')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('check', 'run'))
    p.add_argument('--base', required=True, type=Path)
    p.add_argument('--reference', type=Path)
    p.add_argument('--parts', nargs='+', type=int, choices=range(2, 9), default=list(range(2, 9)))
    p.add_argument('--dtype', choices=('float16', 'float32'), default='float16')
    args = p.parse_args()
    base = args.base.resolve(strict=True)
    dest = base/'FR_UNet_audit'
    protocol = dict(weights=SHA256, dtype=args.dtype, threshold=.5, tta='D4', side=672,
                    inference_sha256=sha256(Path(__file__).with_name('kaggle_part01.py')))
    with RunLock(dest/'.batch.lock'):
        if args.action == 'check':
            ref = args.reference or base/'新分割_part_01'
            if not args.reference and not ref.exists():
                ref = base/'新分割part_01'
            check(load_model(), base, ref.resolve(strict=True), dest/'check', protocol)
        else:
            path = dest/'check/check.json'
            if not path.exists() or json.loads(path.read_text(encoding='utf-8'))['protocol'] != protocol:
                p.error('请先用相同配置执行 check 并核对十张复现结果')
            batch(load_model(), base, dest, protocol, args.parts)


if __name__ == '__main__':
    main()
