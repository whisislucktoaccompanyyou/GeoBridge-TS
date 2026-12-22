from pathlib import Path
import argparse, hashlib, sys, time, random, json
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'third_party/FR-UNet'))
from models.fr_unet import FR_UNet
TRAIN=[26,27,30,33,34,35,36,39]
assert not set(TRAIN)&{21,22,23,24,25,28,29,31,32,37,38,40}

def main():
    parser = argparse.ArgumentParser(description="Optional DRIVE reproduction, not needed for inference")
    parser.add_argument('--drive-training', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'weights/fr_unet/chase_checkpoint.pth')
    args = parser.parse_args()
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != 'a451f687980e8f2b11b5922fdb05f62f6c72fb8344811a0a736409792d0eacf4':
        raise ValueError("Unexpected CHASEDB1 checkpoint")
    args.output.mkdir(parents=True, exist_ok=False)
    DATA = args.drive_training
    random.seed(131); np.random.seed(131); torch.manual_seed(131)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=True
    def load(n):
        a=np.asarray(Image.open(DATA/f'images/{n}_training.tif').convert('L'),dtype=np.float32)/255
        a=(a-a.min())/(a.max()-a.min())
        g=np.asarray(Image.open(DATA/f'1st_manual/{n}_manual1.gif').convert('L'),dtype=np.float32)/255
        m=np.asarray(Image.open(DATA/f'mask/{n}_training_mask.gif').convert('L'))>127
        return a,g,m
    train=[load(n) for n in TRAIN]
    v,vg,vm=load(40)
    vx=F.pad(torch.from_numpy(v)[None,None].cuda(),(0,27,0,8))
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    assert ck['config']['data_set']['name']=='CHASEDB1'
    model=FR_UNet().cuda()
    model.load_state_dict({k.removeprefix('module.'):v for k,v in ck['state_dict'].items()})
    del ck
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-5)
    scaler=torch.amp.GradScaler('cuda')
    steps=600
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=1e-5)
    best=-1; t0=time.time(); history=[]
    for step in range(1,steps+1):
        model.train(); xb=[]; yb=[]; mb=[]
        for b in range(24):
            a,g,m=random.choice(train)
            for attempt in range(20):
                yy=random.randrange(584-64); xx=random.randrange(565-64)
                if m[yy+32,xx+32]: break
            z=np.stack([a[yy:yy+64,xx:xx+64],g[yy:yy+64,xx:xx+64],m[yy:yy+64,xx:xx+64]])
            z=np.rot90(z,random.randrange(4),axes=(1,2))
            if random.random()<.5: z=z[:,:,::-1]
            z=np.ascontiguousarray(z)
            image=z[0]
            if random.random()<.5:
                image=np.clip(image**random.uniform(.8,1.2)*random.uniform(.9,1.1),0,1)
            xb.append(image); yb.append(z[1]); mb.append(z[2])
        x=torch.from_numpy(np.stack(xb))[:,None].cuda()
        y=torch.from_numpy(np.stack(yb))[:,None].cuda()
        m=torch.from_numpy(np.stack(mb))[:,None].cuda()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            logits=model(x)
            bce=(F.binary_cross_entropy_with_logits(logits,y,reduction='none')*m).sum()/m.sum()
            prob=torch.sigmoid(logits).float()*m
            target=y*m
            dice=1-(2*(prob*target).sum((1,2,3))+1)/(prob.sum((1,2,3))+target.sum((1,2,3))+1)
            loss=.65*bce+.35*dice.mean()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),5)
        scaler.step(optimizer); scaler.update(); scheduler.step()
        if step%50==0:
            print('step',step,'loss',round(float(loss),4),'seconds',round(time.time()-t0,1),flush=True)
        if step%100==0:
            model.eval()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                p=torch.sigmoid(model(vx))[0,0,:584,:565].float().cpu().numpy()>=.5
            p=p&vm; g=(vg>.5)&vm
            tp=(p&g).sum(); fp=(p&~g).sum(); fn=(~p&g).sum()
            score=float(2*tp/(2*tp+fp+fn)); history.append({'step':step,'validation_40_dice':score})
            print('VALIDATION 40',score,flush=True)
            if score>best:
                best=score
                torch.save({'state_dict':model.state_dict(),'train_ids':TRAIN,'validation_ids':[40],
                            'base_pretraining':'CHASEDB1','step':step,'validation_dice':score},args.output/'preview_reproduced.pth')
    (args.output/'preview_training_metadata.json').write_text(json.dumps({'train_ids':TRAIN,'validation_ids':[40],
        'preview_id':25,'history':history,'best_validation_dice':best,'seconds':time.time()-t0},indent=2),encoding='utf8')


if __name__ == '__main__':
    main()
