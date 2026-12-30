#!/usr/bin/env python3
"""Complete missing part_01 FR-UNet probabilities without replacing masks."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from PIL import Image
from kaggle_part01 import load_model, ROOT
from batch import infer
from configuration import sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, default=ROOT.parent/'kaggle(good)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--check-count', type=int, default=10)
    p.add_argument('--run', action='store_true')
    args = p.parse_args()
    base = args.base.resolve()
    photos = sorted((base/'part_01').glob('*.jpeg'))
    reference = base/'新分割_part_01'
    probs = base/'FR_UNet_probabilities'/'part_01'
    audit = base/'FR_UNet_audit'/'part_01'
    probs.mkdir(parents=True, exist_ok=True); audit.mkdir(parents=True, exist_ok=True)
    net = load_model(args.device)
    checks=[]
    for photo in photos[:args.check_count]:
        prob, mask = infer(net, photo)
        ref=np.asarray(Image.open(reference/(photo.stem+'.png')).convert('L'))>0
        if ref.shape != mask.shape: raise ValueError(f'尺寸不匹配 {photo.name}')
        predicted = mask > 0
        den=int(ref.sum()+predicted.sum()); dice=2*int((ref & predicted).sum())/den if den else None
        checks.append({'image': photo.name, 'agreement': dice, 'reference_pixels': int(ref.sum()), 'predicted_pixels': int(predicted.sum())})
    mean=float(np.mean([x['agreement'] for x in checks if x['agreement'] is not None]))
    print(json.dumps({'check_count':len(checks),'mean_agreement':mean,'checks':checks},ensure_ascii=False,indent=2),flush=True)
    if not args.run: return
    started=time.time(); done=0
    for photo in photos:
        target=probs/(photo.stem+'.npy'); meta=audit/(photo.stem+'.json')
        if target.exists() and meta.exists(): done+=1; continue
        prob, mask = infer(net, photo)
        if prob.ndim != 2 or not np.isfinite(prob).all() or prob.min()<0 or prob.max()>1: raise ValueError(f'概率异常 {photo}')
        tmp=target.with_suffix('.npy.partial')
        with tmp.open('wb') as stream: np.save(stream,prob.astype(np.float16))
        record={'protocol':{'weights':'preview_finetuned.pth','threshold':.5,'tta':'D4','dtype':'float16'},
                'image':str(photo),'original_sha256':sha256(photo),'probability_sha256':sha256(tmp),
                'reference_mask':str(reference/(photo.stem+'.png')),'seconds':time.time()-started}
        meta.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        tmp.replace(target); done+=1
        if done==1 or done%50==0 or done==len(photos):
            print(f'part_01 probability {done}/{len(photos)} elapsed={time.time()-started:.1f}s',flush=True)
    (audit/'complete.json').write_text(json.dumps({'count': done, 'total': len(photos), 'finished_at': time.time()}, indent=2)+'\n', encoding='utf-8')
    print(f'完成 part_01 概率文件 {done}/{len(photos)}',flush=True)


if __name__=='__main__': main()
