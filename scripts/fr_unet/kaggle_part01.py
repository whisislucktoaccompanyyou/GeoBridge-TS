"""Original part_01 geometry, D4 inference and mask threshold, adapted to Linux paths."""
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'third_party/FR-UNet'))
from models.fr_unet import FR_UNet

WEIGHTS = ROOT/'weights/fr_unet/preview_finetuned.pth'
SHA256 = 'a3169256d5412806e856f3911b98d6b75ba296523efabd91f7afc46a68df75c8'
side = 672


def load_model(device='cuda'):
    import hashlib
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected preview_finetuned.pth")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(20261217)
    torch.backends.cudnn.benchmark=True
    net=FR_UNet().to(device=device,memory_format=torch.channels_last).eval()
    net.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    return net


def prep(f):
    with Image.open(f) as im:
        w,h=im.size
        im.draft('RGB',(800,600))
        a=np.array(im.convert('L'))
    H,B=a.shape
    # Estimate the horizontal extent of the fundus from the central band.
    prof=np.median(a[H*45//100:H*55//100:4],axis=0)
    cols=np.flatnonzero(prof>max(9,float(np.percentile(prof,80))*.10))
    if len(cols)>B*.50:
        cx=(cols[0]+cols[-1]+1)*.5
        width=cols[-1]-cols[0]+1
    else: cx=B*.5; width=B*.82
    scale=min(620./width,648./H)
    ww,hh=round(B*scale),round(H*scale)
    a=cv2.resize(a,(ww,hh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
    left=round(cx*ww/B-side/2)
    top=(hh-side)//2
    x0=max(0,left); x1=min(ww,left+side)
    frame=np.zeros((side,side),np.float32)
    img=a[:,x0:x1].astype(np.float32)
    img=(img-img.min())/max(1.,float(img.max()-img.min()))
    frame[-top:hh-top,x0-left:x1-left]=img
    return frame,(w,h,ww,hh,left,top,x0,x1)


def restore(p,geo):
    w,h,ww,hh,left,top,x0,x1=geo
    r=np.zeros((hh,ww),np.float32)
    r[:,x0:x1]=p[-top:hh-top,x0-left:x1-left]
    out=cv2.resize(r,(w,h),interpolation=cv2.INTER_LINEAR)
    mask=cv2.compare(out,0.5,cv2.CMP_GE)
    return out, mask


@torch.inference_mode()
def predict(net,a):
    x=torch.from_numpy(a)[None,None].cuda()
    pred=[]
    with torch.autocast('cuda',dtype=torch.float16):
        for flip in [False,True]:
            z=x.flip(-1) if flip else x
            for k in (0,2):
                v=torch.cat([torch.rot90(z,j,(-2,-1)) for j in [k,k+1]],dim=0)
                y=torch.sigmoid(net(v.contiguous(memory_format=torch.channels_last)))
                for t in (0,1):
                    q=torch.rot90(y[t,0],-k-t,(-2,-1))
                    pred.append((q.flip(-1) if flip else q).float())
    p=torch.stack(pred).mean(0).cpu().numpy()
    if not np.isfinite(p).all():
        raise ValueError('Non-finite prediction')
    return p
