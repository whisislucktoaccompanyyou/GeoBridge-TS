"""Training and staged evaluation for the approved FIVES four-method study."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import csv
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageOps, ImageDraw
import torch
from torch.nn import functional as F

from configuration import fingerprint, sha256
from data.fundus_manifest import atomic_json
from data.fives_four_methods import read_jsonl, save_image
from data.paired_pseudo import StatefulSampler, restore_probability
from data.suite_transforms import structure_targets
from model.method_suite import RGBUNet, StructureAuxUNet, primary_logits
from model.ema_teacher import make_teacher, update_ema
from training.checkpoints import seed_everything, rng_state, restore_rng
from training.losses import segmentation_loss
from training.evaluation import segmentation_metrics
from training.suite_evaluation import METRICS
from training.suite_reports import write_csv, save_curve

METHOD_NAMES = {
    'baseline': '实验一·纯人工监督',
    'pseudo': '实验二·伪标签预训练后人工微调',
    'teacher': '实验三·人工预热后伪标签与教师联合训练',
    'structure': '实验四·伪标签结构预训练后人工微调',
}


def make_plan(cfg, prepared):
    jobs=[]
    for method in ('pseudo','structure'):
        jobs.append(dict(id='pretrain_'+method, kind='pretrain_'+method, method=method,
                         count=None, steps=cfg['pretrain_epochs']*prepared['counts']['kaggle_accepted'],
                         deps=[]))
    for n in cfg['counts']:
        jobs.append(dict(id=f'warmup_{n}',kind='warmup',method='warmup',count=n,
                         steps=cfg['warmup_steps'],deps=[]))
        for method in METHOD_NAMES:
            dependency = f'warmup_{n}' if method in ('baseline','teacher') else 'pretrain_'+method
            jobs.append(dict(id=f'{method}_{n}',kind='joint' if method=='teacher' else
                             'continuation' if method=='baseline' else 'finetune',method=method,
                             count=n,steps=cfg['continuation_steps'] if method in ('baseline','teacher')
                             else cfg['finetune_steps'],deps=[dependency]))
    training_ids=[j['id'] for j in jobs]
    # Test labels are never used before every training and selection job is fixed.
    for source in list(jobs):
        jobs.append(dict(id='evaluate_'+source['id'],kind='evaluate',method=source['method'],
                         count=source['count'],steps=sum(prepared['counts'][k] for k in
                         ('fives_test','drive_test','stare_test')),source=source['id'],
                         deps=training_ids))
    return jobs


@lru_cache(maxsize=128)
def _cached_image(path):
    with Image.open(path) as raw:
        return np.array(raw)


@lru_cache(maxsize=64)
def _cached_structure(path):
    with np.load(path) as data:
        return data['target'],data['weight']


def augmentation(seed):
    rng=random.Random(seed)
    return rng.randrange(4),rng.randrange(2)


def sample_cached(row, seed, structure=False):
    turns,flip=augmentation(seed)
    def tensor(arr,normal=True):
        if arr.ndim==2: arr=arr[None]
        elif arr.shape[0] not in (1,2): arr=arr.transpose(2,0,1)
        arr=np.rot90(arr,turns,axes=(-2,-1))
        if flip: arr=np.flip(arr,-1)
        result=torch.from_numpy(arr.copy()).float()
        return result/255 if normal else result
    batch={key:tensor(_cached_image(row[path])) for key,path in
           [('image','cached_image'),('mask','cached_mask'),('valid','cached_fov')]}
    if row.get('probability_path'):
        raw = np.load(row['probability_path'], allow_pickle=False)
        if raw.ndim != 2 or not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
            raise ValueError(f'概率图格式或范围错误 {row["sample_id"]}')
        info = row['transform']
        resized = Image.fromarray(raw.astype(np.float32), mode='F').resize(
            (info['width'], info['height']), Image.Resampling.BILINEAR)
        canvas = Image.new('F', (info['canvas'], info['canvas']), 0)
        canvas.paste(resized, (info['left'], info['top']))
        batch['probability'] = tensor(np.asarray(canvas, dtype=np.float32), False)
    if structure:
        target,weight=_cached_structure(row['cached_structure'])
        batch.update(structure_target=tensor(target,False),structure_weight=tensor(weight,False))
    return batch


def _batch(rows, seeds, device, structure=False):
    batches=[sample_cached(r,s,structure) for r,s in zip(rows,seeds)]
    return {k:torch.stack([b[k] for b in batches]).to(device) for k in batches[0]}


def segmentation(logits,batch,weight=None):
    if isinstance(logits, dict):
        logits = primary_logits(logits)
    return segmentation_loss(logits.sigmoid(),batch['mask'],batch['valid'] if weight is None else weight)


def structure_loss(output,batch,cfg):
    pred=output['structure_logits'].sigmoid()
    target,weight=batch['structure_target'],batch['structure_weight']
    skeleton=segmentation_loss(pred[:,:1],target[:,:1],weight)
    distance=((pred[:,1:]-target[:,1:]).abs()*weight).sum()/weight.sum().clamp_min(1)
    return cfg['skeleton_weight']*skeleton+cfg['distance_weight']*distance


def teacher_losses(student,teacher,batch,cfg,seed):
    """Same geometry in weak/strong views; no label-derived spatial transforms."""
    rng=random.Random(seed)
    with torch.no_grad():
        teacher_prob=teacher(batch['image']).sigmoid()
        confident=(teacher_prob>=cfg['confidence'])|(teacher_prob<=1-cfg['confidence'])
        agree=(teacher_prob>=.5)==(batch['mask']>=.5)
        weight=torch.where(agree & confident,1.,cfg['disagreement_weight'])*batch['valid']
    # Strong view alters only RGB, retaining potential thin-vessel disagreements.
    gamma=batch['image'].new_tensor([rng.uniform(.8,1.2) for _ in range(3)])[None,:,None,None]
    strong=(batch['image'].pow(gamma)*rng.uniform(.9,1.1)).clamp(0,1)
    logits=student(strong)
    pseudo=segmentation(logits,batch,weight)
    pixel=(logits.sigmoid()-teacher_prob).square()
    reliable=confident*batch['valid']
    pieces=[]
    fractions={}
    for name,region in [('foreground',teacher_prob>=.5),('background',teacher_prob<.5)]:
        w=reliable*region
        denom=w.sum()
        if denom.item()>0:pieces.append((pixel*w).sum()/denom)
        fractions['reliable_'+name]=float(denom/batch['valid'].sum().clamp_min(1))
    consistency=torch.stack(pieces).mean() if pieces else pixel.sum()*0
    return pseudo,consistency,fractions


def build_model(cfg,structure=False):
    model=StructureAuxUNet if structure else RGBUNet
    return model(base_channels=cfg['base_channels'],depth=cfg['depth'])


def base_weights(state):
    return {key:value for key,value in state.items() if not key.startswith('structure_head.')}


def save_state(path,state):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    torch.save(state,temp);temp.replace(path)


@lru_cache(maxsize=24)
def _native_masks(mask_path,fov_path):
    with Image.open(mask_path) as raw:mask=np.asarray(raw.convert('L'))>0
    with Image.open(fov_path) as raw:valid=np.asarray(raw.convert('L'))>0
    return mask,valid


@torch.inference_mode()
def validate(model,rows,device):
    model.eval()
    scores=[]
    for row in rows:
        x=torch.from_numpy(_cached_image(row['cached_image']).copy()).permute(2,0,1)[None].to(device).float()/255
        pred=restore_probability(primary_logits(model(x))[0,0].sigmoid(),row['transform'])>=.5
        truth,valid=_native_masks(row['gt_mask_path'],row['fov_path'])
        p,g=pred&valid,truth&valid
        denominator=p.sum()+g.sum()
        if denominator:scores.append(float(2*(p&g).sum()/denominator))
    if not scores:raise ValueError('验证集 Dice 均未定义')
    model.train()
    return float(np.mean(scores))


def run_training(cfg,prepared,job,root,device,resume=False):
    folder=Path(root)/'jobs'/job['id'];folder.mkdir(parents=True,exist_ok=True)
    seed_everything(cfg['seed'])
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    variant=job.get('variant','standard')
    is_pretrain=job['kind'].startswith('pretrain_')
    is_structure=job['kind']=='pretrain_structure' or variant == 'structure_finetune'
    model=build_model(cfg,is_structure).to(device)
    job_hash=fingerprint(dict(config=cfg,data=prepared['data_hash'],job=job))
    source=[] if is_pretrain else read_jsonl(prepared['paths']['train_'+str(job['count'])])
    validation=read_jsonl(prepared['paths']['validation'])
    pool=read_jsonl(prepared['paths']['kaggle']) if is_pretrain or job['kind']=='joint' or variant == 'mixed' else []
    initialization='random'
    if job['deps']:
        initial=Path(root)/'jobs'/job['deps'][0]/'selected.pt'
        state=torch.load(initial,map_location='cpu',weights_only=True)
        if state['data_hash']!=prepared['data_hash']:raise ValueError('初始化数据指纹错误')
        # E12-B deliberately retains the auxiliary structure head. Other branches
        # export and load the deployment (single segmentation head) weights.
        source_state = state['model'] if variant == 'structure_finetune' else base_weights(state['model'])
        model.load_state_dict(source_state,strict=True)
        initialization=dict(source=job['deps'][0],sha256=sha256(initial),selected_step=state['step'],
                            validation_dice=state.get('val_dice'))
    teacher=make_teacher(model) if job['kind']=='joint' else None
    if job['kind']=='finetune':
        groups=[dict(params=model.encoder.parameters(),lr=cfg['encoder_lr']),
                dict(params=[p for n,p in model.named_parameters() if not n.startswith('encoder.')],lr=cfg['decoder_lr'])]
    else:groups=model.parameters()
    optimizer=torch.optim.AdamW(groups,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    # Baseline and joint continuation start new samplers/optimizers identically.
    global_offset=cfg['warmup_steps'] if job['kind'] in ('joint','continuation') else 0
    samplers={}
    if source:samplers['human']=StatefulSampler(len(source),cfg['seed']+global_offset)
    if pool:samplers['pseudo']=StatefulSampler(len(pool),cfg['seed']+1+global_offset)
    atomic_json(folder/'config.json',dict(job=job,cfg=cfg,data_hash=prepared['data_hash'],
                initialization=initialization,teacher_guides_student=teacher is not None,
                input_samples=len(source),kaggle_samples=len(pool),job_hash=job_hash))
    start,best,curve,running,interval=0,None,[],{},0
    last=folder/'last.pt'
    if resume and last.is_file():
        state=torch.load(last,map_location='cpu',weights_only=False)
        if state['job_hash']!=job_hash:raise ValueError('断点配置/数据指纹不符')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        if teacher is not None:teacher.load_state_dict(state['teacher'])
        for name,sampler in samplers.items():sampler.load_state_dict(state['samplers'][name])
        restore_rng(state['rng'],device)
        start,best,curve,running,interval=(state[k] for k in ('step','best','curve','running','interval'))
        del state
    else:
        if not is_pretrain:
            best=validate(model,validation,device)
            save_state(folder/'selected.pt',dict(model=model.state_dict(),step=0,global_step=global_offset,
                       val_dice=best,job_hash=job_hash,data_hash=prepared['data_hash']))
            curve.append(dict(phase=job['kind'],epoch=0,step=0,loss=None,source_val_dice=best,best_dice=best))
    began=time.time();last_update=0
    def progress(step,stage='training'):
        nonlocal last_update
        last_update=time.time()
        atomic_json(folder/'progress.json',dict(stage=stage,kind=job['kind'],step=step,total=job['steps'],
                    initial_step=start,elapsed=last_update-began,updated_at=last_update,pid=os.getpid(),
                    device=device,best_val_dice=best))
    progress(start)
    model.train()
    for step in range(start+1,job['steps']+1):
        absolute=global_offset+step
        if variant == 'fixed_bn':
            # Keep affine parameters trainable while freezing running statistics.
            for module in model.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.eval()
        if variant == 'progressive':
            # 1-1000 decoder only, 1001-3000 bottleneck + last encoder block,
            # then the complete network. Optimizer state remains intact.
            for parameter in model.parameters():
                parameter.requires_grad_(True)
            if step <= 1000:
                for parameter in model.encoder.parameters():
                    parameter.requires_grad_(False)
            elif step <= 3000:
                for parameter in model.encoder.encoders[:-1].parameters():
                    parameter.requires_grad_(False)
        optimizer.zero_grad(set_to_none=True)
        numbers={}
        other=0.0
        use_human = bool(source) and not (variant == 'mixed' and absolute % 4 == 0)
        if use_human:
            human=_batch([source[samplers['human'].next()]],[cfg['seed']+4*absolute],device)
            human_output=model(human['image'])
            human_loss=segmentation(human_output,human)
            if variant == 'cldice':
                # Differentiable soft skeletonization. The max-pool formulation is
                # stable for empty masks and keeps the prediction branch in graph.
                pred=primary_logits(human_output).sigmoid()
                skel=pred
                for _ in range(int(job.get('soft_skeleton_iterations',10))):
                    eroded=-torch.nn.functional.max_pool2d(-skel,3,1,1)
                    opened=torch.nn.functional.max_pool2d(eroded,3,1,1)
                    skel=torch.relu(skel-opened)
                target=human['mask']
                target_skel=target
                for _ in range(int(job.get('soft_skeleton_iterations',10))):
                    eroded=-torch.nn.functional.max_pool2d(-target_skel,3,1,1)
                    opened=torch.nn.functional.max_pool2d(eroded,3,1,1)
                    target_skel=torch.relu(target_skel-opened)
                valid=human['valid']
                recall=(2*(skel*target*valid).sum()+1e-6)/((skel*valid).sum()+(target*valid).sum()+1e-6)
                precision=(2*(target_skel*pred*valid).sum()+1e-6)/((target_skel*valid).sum()+(pred*valid).sum()+1e-6)
                human_loss=human_loss+float(job.get('cldice_weight',0.2))*(1-(2*precision*recall/(precision+recall+1e-6)))
            elif variant == 'error_weighted':
                # A fixed, pre-computed proxy for FN/FP emphasis. It is derived
                # from the current batch labels and never feeds validation data.
                weight=human['valid']*(1+2*(human['mask']>0).float())
                human_loss=segmentation(primary_logits(human_output),human,weight)
            if variant == 'structure_finetune' and isinstance(human_output,dict):
                # Derive the auxiliary target from the same manually labelled
                # canvas. This head is exported separately from deployment.
                target, target_weight = structure_targets(
                    human['mask'][0].detach().cpu(), human['valid'][0].detach().cpu(),
                    cfg['structure_min_pixels'], cfg['structure_distance_radius'])
                aux_batch=dict(human, structure_target=target[None].to(device),
                               structure_weight=target_weight[None].to(device))
                human_loss=human_loss+structure_loss(human_output,aux_batch,cfg)
            human_loss.backward()
            numbers['human_loss']=float(human_loss)
        use_pseudo = bool(pool) and (is_pretrain or job['kind']=='joint' or
                                     variant != 'mixed' or absolute % 4 == 0)
        if use_pseudo:
            batch_size=2 if job['kind']=='joint' else 1
            indices=[samplers['pseudo'].next() for _ in range(batch_size)]
            batch=_batch([pool[i] for i in indices],
                         [cfg['seed']+100000+absolute*4+i for i in range(batch_size)],device,is_structure)
            if job['kind']=='joint':
                pseudo,consistency,stats=teacher_losses(model,teacher,batch,cfg,cfg['seed']+absolute)
                weight=cfg['consistency_weight']*min(1,step/cfg['consistency_ramp'])
                other=cfg['pseudo_weight']*pseudo+weight*consistency
                numbers.update(pseudo_loss=float(pseudo),consistency_loss=float(consistency),lambda_consistency=weight,**stats)
            else:
                output=model(batch['image'])
                if variant in ('confidence_weighted', 'soft_probability'):
                    if 'probability' not in batch:
                        raise ValueError(f'{variant} 需要离线 FR-UNet 概率图')
                    probability=batch['probability'].clamp(0,1)
                    if variant == 'confidence_weighted':
                        confidence=batch['valid']*(0.3+0.7*(2*probability-1).abs())
                        other=segmentation(primary_logits(output),batch,confidence)
                    else:
                        logits=primary_logits(output)
                        prob=logits.sigmoid()
                        weight=batch['valid']
                        bce=torch.nn.functional.binary_cross_entropy(prob,probability,reduction='none')
                        dice=1-(2*(probability*prob*weight).sum()+1e-6)/((prob*weight).sum()+(probability*weight).sum()+1e-6)
                        other=(bce*weight).sum()/weight.sum().clamp_min(1)+dice
                else:
                    other=segmentation(primary_logits(output),batch)
                numbers['pseudo_loss']=float(other)
                if is_structure:
                    auxiliary=structure_loss(output,batch,cfg)
                    other=other+auxiliary;numbers['structure_loss']=float(auxiliary)
            other.backward()
        total=numbers.get('human_loss',0.)+(float(other) if pool else 0.)
        if not math.isfinite(total):raise FloatingPointError(f'{job["id"]} 第 {step} 步损失非有限值')
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        if teacher is not None:update_ema(model,teacher,cfg['ema_decay'])
        numbers['loss']=total
        for key,value in numbers.items():running[key]=running.get(key,0.)+value
        interval+=1
        final=step==job['steps']
        reporting=step%cfg['validate_every']==0 or final
        if reporting:
            score=None
            if not is_pretrain:
                progress(step,'validation')
                score=validate(model,validation,device)
                if score>best:
                    best=score
                    save_state(folder/'selected.pt',dict(model=model.state_dict(),step=step,
                               global_step=absolute,val_dice=score,job_hash=job_hash,
                               data_hash=prepared['data_hash']))
            curve.append(dict(phase=job['kind'],epoch=step/cfg['validate_every'],step=step,
                              **{k:v/interval for k,v in running.items()},
                              source_val_dice=score,best_dice=best))
            # Dict keys remain fixed within a training phase.
            columns=list(dict.fromkeys(k for r in curve for k in r))
            write_csv(folder/'training_curve.csv',[{k:r.get(k) for k in columns} for r in curve])
            running={};interval=0
            print(f'{job["id"]} {step}/{job["steps"]} loss={total:.5f} val={score}',flush=True)
        if reporting or step%cfg['checkpoint_every']==0:
            progress(step,'checkpoint')
            save_state(last,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                       teacher=teacher.state_dict() if teacher is not None else None,step=step,
                       best=best,curve=curve,running=running,interval=interval,
                       samplers={k:s.state_dict() for k,s in samplers.items()},rng=rng_state(device),job_hash=job_hash))
        if final or reporting or time.time()-last_update>=10:progress(step)
    # A resumed finished phase still exports all final artifacts.
    save_state(folder/'final.pt',dict(model=model.state_dict(),teacher=teacher.state_dict() if teacher is not None else None,
               step=job['steps'],teacher_updates=job['steps'] if teacher is not None else 0,
               data_hash=prepared['data_hash'],job_hash=job_hash))
    if is_pretrain:
        exported=model.state_dict() if job.get('keep_structure_head') else base_weights(model.state_dict())
        save_state(folder/'selected.pt',dict(model=exported,step=job['steps'],
                   global_step=job['steps'],val_dice=None,data_hash=prepared['data_hash'],job_hash=job_hash))
    columns=list(dict.fromkeys(k for row in curve for k in row))
    save_curve(folder,[{k:row.get(k) for k in columns} for row in curve])
    selected=torch.load(folder/'selected.pt',map_location='cpu',weights_only=True)
    atomic_json(folder/'training_result.json',dict(job=job,initialization=initialization,
                selected_step=selected['step'],selected_global_step=selected['global_step'],
                selected_val_dice=selected['val_dice'],selected_sha256=sha256(folder/'selected.pt'),
                data_hash=prepared['data_hash'],mock=cfg['mock'],finished_at=time.time()))


def _evaluate_image(row,prob,folder):
    truth,valid=_native_masks(row['gt_mask_path'],row['fov_path'])
    truth,valid=truth.copy(),valid.copy()
    metrics=segmentation_metrics(prob,truth,valid,.5)
    sid=row['sample_id'];folder=Path(folder)
    np.save(folder/(sid+'.prob.npy'),prob.astype(np.float32))
    pred=prob>=.5
    save_image(folder/(sid+'.mask.png'),pred.astype(np.uint8)*255)
    save_image(folder/(sid+'.prob.png'),np.rint(prob*255).astype(np.uint8))
    errors=np.zeros((*truth.shape,3),np.uint8)
    errors[pred&truth&valid]=[0,255,0]
    errors[~pred&truth&valid]=[255,0,0]
    errors[pred&~truth&valid]=[0,0,255]
    save_image(folder/(sid+'.error.png'),errors)
    with Image.open(row['image_path']) as im:rgb=np.array(ImageOps.exif_transpose(im).convert('RGB'))
    rgb[pred&valid]=(.5*rgb[pred&valid]+[0,127.5,0]).astype(np.uint8)
    save_image(folder/(sid+'.overlay.png'),rgb)
    return dict(sample_id=sid,**metrics)


@torch.inference_mode()
def run_evaluation(cfg,prepared,job,root,device):
    folder=Path(root)/'jobs'/job['id'];folder.mkdir(parents=True,exist_ok=True)
    source=Path(root)/'jobs'/job['source']/'selected.pt'
    selected=torch.load(source,map_location='cpu',weights_only=True)
    if selected['data_hash']!=prepared['data_hash']:raise ValueError('测试权重数据指纹错误')
    model=build_model(cfg).to(device);model.load_state_dict(base_weights(selected['model']),strict=True);model.eval()
    source_hash=sha256(source)
    atomic_json(folder/'config.json',dict(job=job,source_sha256=source_hash,source_selected_step=selected['step'],
                source_val_dice=selected['val_dice'],threshold=.5,data_hash=prepared['data_hash'],mock=cfg['mock']))
    completed=0;began=time.time();last_update=0;dataset_means={}
    for dataset in ('fives','drive','stare'):
        rows=read_jsonl(prepared['paths'][dataset+'_test'])
        out=folder/dataset;out.mkdir(parents=True,exist_ok=True)
        # Recover per-image metrics without repeating completed native-resolution evaluation.
        records=[];pending=[]
        with ThreadPoolExecutor(max_workers=cfg['metrics_workers']) as executor:
            def collect_one():
                nonlocal completed,last_update
                row,future=pending.pop(0)
                result=future.result();atomic_json(out/(row['sample_id']+'.metrics.json'),result)
                records.append(result);completed+=1
                now=time.time()
                if now-last_update>=5 or completed==job['steps']:
                    atomic_json(folder/'progress.json',dict(stage='evaluation',kind='evaluate',dataset=dataset,
                                step=completed,total=job['steps'],initial_step=0,elapsed=now-began,
                                updated_at=now,pid=os.getpid(),device=device))
                    last_update=now
            for row in rows:
                per_image=out/(row['sample_id']+'.metrics.json')
                if per_image.is_file():
                    records.append(json.loads(per_image.read_text()));completed+=1;continue
                x=torch.from_numpy(_cached_image(row['cached_image']).copy()).permute(2,0,1)[None].to(device).float()/255
                prob=restore_probability(model(x)[0,0].sigmoid(),row['transform'])
                if not np.isfinite(prob).all():raise FloatingPointError('预测中存在非有限值')
                pending.append((row,executor.submit(_evaluate_image,row,prob,out)))
                if len(pending)>=cfg['metrics_workers']:collect_one()
            while pending:collect_one()
        order={row['sample_id']:i for i,row in enumerate(rows)}
        records.sort(key=lambda r:order[r['sample_id']])
        write_csv(out/'metrics.csv',records)
        means={};defined={}
        for metric in METRICS:
            values=[r[metric] for r in records if r[metric] is not None]
            means[metric]=float(np.mean(values)) if values else None
            defined[metric]=len(values)
        summary=dict(equal_image_mean=means,defined_samples=defined,total_samples=len(rows),dataset=dataset,
                     threshold=.5,mock=cfg['mock'],source_sha256=source_hash,selected_step=selected['step'],
                     source_val_dice=selected['val_dice'],test_label_hashes={r['sample_id']:r['label_sha256'] for r in rows},
                     data_hash=prepared['data_hash'],aggregation='equal image mean at native resolution within FOV')
        atomic_json(out/'summary.json',summary);dataset_means[dataset]=means
    atomic_json(folder/'evaluation_result.json',dict(job=job,source_sha256=source_hash,metrics=dataset_means,
                data_hash=prepared['data_hash'],mock=cfg['mock'],finished_at=time.time()))
