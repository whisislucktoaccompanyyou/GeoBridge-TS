#!/usr/bin/env python3
"""E15 FR-UNet A/B/C single-process screen with resumable checkpoints."""
from __future__ import annotations
import argparse, json, os, random, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

PROJECT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(PROJECT/'third_party/FR-UNet'))
from models.fr_unet import FR_UNet

def rows(path): return [json.loads(x) for x in Path(path).read_text(encoding='utf-8-sig').splitlines() if x.strip()]

def tensor(row, key, side, device):
    path=row[key]
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im)
        if key=='image_path':
            a=np.asarray(im.convert('L'),np.float32); a=(a-a.min())/max(1.,float(a.max()-a.min()))
            fill=0.; interp=Image.Resampling.BILINEAR
        else:
            a=np.asarray(im.convert('L'),np.float32)/255.; fill=0.; interp=Image.Resampling.NEAREST
        h,w=a.shape; scale=min(side/w,side/h); nw,nh=round(w*scale),round(h*scale)
        z=np.full((side,side),fill,np.float32); q=np.asarray(Image.fromarray(a).resize((nw,nh),interp));
        z[(side-nh)//2:(side-nh)//2+nh,(side-nw)//2:(side-nw)//2+nw]=q
    return torch.from_numpy(z[None,None]).to(device)

def loss(logits,target,valid):
    p=logits.sigmoid(); b=(F.binary_cross_entropy_with_logits(logits,target,reduction='none')*valid).sum()/valid.sum().clamp_min(1)
    d=1-(2*(p*target*valid).sum()+1)/((p*valid).sum()+(target*valid).sum()+1)
    return .65*b+.35*d

@torch.inference_mode()
def validate(net,items,device,side):
    net.eval(); scores=[]
    for r in items:
        x=tensor(r,'image_path',side,device); y=tensor(r,r['label_key'],side,device); v=tensor(r,'fov_path',side,device) if r.get('fov_path') else torch.ones_like(y)
        p=(net(x).sigmoid()>.5)&(v>.5); g=(y>.5)&(v>.5); den=p.sum()+g.sum()
        if den: scores.append(float(2*(p&g).sum()/den))
    net.train(); return float(np.mean(scores)) if scores else None

def main():
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=('A','B','C'),required=True)
    p.add_argument('--prepared',type=Path,default=PROJECT/'runs/fives_e10_e15_20261222_all_new/data/prepared.json')
    p.add_argument('--run-dir',type=Path,required=True); p.add_argument('--device',default='cuda:0'); p.add_argument('--side',type=int,default=512); p.add_argument('--steps',type=int,default=8000); p.add_argument('--pretrain-steps',type=int,default=23103); p.add_argument('--resume',action='store_true'); args=p.parse_args()
    cfg=json.loads(args.prepared.read_text()); device=torch.device(args.device); side=args.side
    human=rows(cfg['paths']['train_64']); val=rows(cfg['paths']['validation']); pseudo=rows(cfg['paths']['kaggle'])
    net=FR_UNet().to(device); start=0; best=-1
    weights=PROJECT/'weights/fr_unet/preview_finetuned.pth'
    if args.mode in ('B','C'):
        state=torch.load(weights,map_location='cpu',weights_only=True); net.load_state_dict(state['state_dict'],strict=True)
    optimizer=torch.optim.AdamW(net.parameters(),lr=3e-4 if args.mode in ('A','C') else 1e-4,weight_decay=1e-5)
    args.run_dir.mkdir(parents=True,exist_ok=True); last=args.run_dir/'last.pt'
    if args.resume and last.exists():
        s=torch.load(last,map_location='cpu',weights_only=False); net.load_state_dict(s['model']); optimizer.load_state_dict(s['optimizer']); start=s['step']; best=s['best']
    random.seed(2026+ord(args.mode)); began=time.time(); total=args.pretrain_steps+args.steps if args.mode in ('A','C') else args.steps
    for step in range(start+1,total+1):
        pre=args.mode in ('A','C') and step<=args.pretrain_steps; pool=pseudo if pre else human; r=pool[(step-1)%len(pool)]
        target_key='pseudo_mask_path' if pre else 'gt_mask_path'; x=tensor(r,'image_path',side,device); y=tensor(r,target_key,side,device); v=torch.ones_like(y)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            l=loss(net(x),y,v)
        l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),5); optimizer.step()
        if step%200==0 or step==total:
            score=None if pre else validate(net,val,device,side); print(f'E15-{args.mode} {step}/{total} loss={float(l):.5f} val={score}',flush=True)
            torch.save({'model':net.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'best':best,'mode':args.mode},last)
            if score is not None and score>best:
                best=score; torch.save({'state_dict':net.state_dict(),'mode':args.mode,'step':step,'validation_dice':score},args.run_dir/'selected.pth')
    (args.run_dir/'result.json').write_text(json.dumps({'mode':args.mode,'step':total,'best_validation_dice':best,'seconds':time.time()-began},indent=2),encoding='utf-8')

if __name__=='__main__': main()
