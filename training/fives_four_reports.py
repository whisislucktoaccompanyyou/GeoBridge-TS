"""Tables from saved results, including pending cells and matched baselines."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import xlsxwriter

from data.fundus_manifest import atomic_json
from data.fives_four_methods import read_jsonl
from training.fives_four_methods import METHOD_NAMES
from training.suite_evaluation import METRICS
from training.suite_reports import write_csv

DATASETS={'fives':'FIVES（200张）','drive':'DRIVE（20张）','stare':'STARE-AH（20张）'}


def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}


def collect(root):
    root=Path(root);cfg=read(root/'config.json');plan=read(root/'plan.json')
    final=[];stages=[]
    for job in plan.get('jobs',[]):
        if job['kind']!='evaluate':continue
        folder=root/'jobs'/job['id']
        for dataset in DATASETS:
            summary=read(folder/dataset/'summary.json')
            if not summary:continue
            expected=read(root/'data/report.json')['counts'][dataset+'_test']
            if summary['mock']!=cfg['mock'] or summary['total_samples']!=expected:
                raise ValueError(f'结果记录的模拟标志或样本量错误 {folder}')
            row=dict(method=job['method'],method_name=METHOD_NAMES.get(job['method'],job['method']),
                     labeled_count=job['count'],dataset=dataset,seed=cfg['seed'],mock=cfg['mock'],
                     n=summary['total_samples'],selected_step=summary['selected_step'],
                     validation_dice=summary['source_val_dice'],**summary['equal_image_mean'],
                     **{'n_'+k:v for k,v in summary['defined_samples'].items()},
                     task_id=job['source'],metrics_path=str((folder/dataset/'metrics.csv').relative_to(root)))
            if job['method'] in METHOD_NAMES:final.append(row)
            else:stages.append(row)
            # Pretraining methods are stages, despite sharing the final method ID.
            if job['source'].startswith('pretrain_'):
                final.remove(row);stages.append(row)
    lookup={(r['method'],r['labeled_count'],r['dataset']):r for r in final}
    for row in final:
        baseline=lookup.get(('baseline',row['labeled_count'],row['dataset']))
        ordinary=lookup.get(('pseudo',row['labeled_count'],row['dataset']))
        row['delta_baseline_pp']=None if not baseline or row['dice'] is None or baseline['dice'] is None else 100*(row['dice']-baseline['dice'])
        row['delta_pseudo_pp']=None if row['method']!='structure' or not ordinary or row['dice'] is None or ordinary['dice'] is None else 100*(row['dice']-ordinary['dice'])
    return cfg,plan,final,stages


def export(root):
    root=Path(root);cfg,plan,rows,stages=collect(root)
    write_csv(root/'all_metrics.csv',rows)
    write_csv(root/'stage_metrics.csv',stages)
    lookup={(r['method'],r['labeled_count'],r['dataset']):r for r in rows}
    previous={(r['task_id'],r['dataset']):r for r in stages}
    def score(method,n,d):return lookup.get((method,n,d),{}).get('dice')
    def stage(source,d):return previous.get((source,d),{}).get('dice')
    now=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')
    tmp=root/'fives_four_methods.tmp.xlsx'
    book=xlsxwriter.Workbook(tmp)
    header=book.add_format(dict(bold=True,bg_color='#193B51',font_color='white',text_wrap=True,align='center',valign='vcenter'))
    percent=book.add_format(dict(num_format='0.00%',align='center'))
    delta=book.add_format(dict(num_format='+0.00;-0.00;0.00',align='center'))
    wrap=book.add_format(dict(text_wrap=True,valign='top'))
    def sheet(name,headers):
        ws=book.add_worksheet(name);ws.freeze_panes(1,1);ws.set_row(0,40)
        ws.write_row(0,0,headers,header);ws.set_column(0,len(headers)-1,24)
        return ws
    def value(ws,r,c,v,fmt=None):
        if v is None:ws.write_blank(r,c,None,fmt)
        elif isinstance(v,bool):ws.write_boolean(r,c,v)
        elif isinstance(v,(float,int)):ws.write_number(r,c,v,fmt)
        else:ws.write(r,c,str(v),fmt)
    for dataset,title in DATASETS.items():
        expected=read(root/'data/report.json').get('counts',{}).get(dataset+'_test',0)
        ws=sheet(dataset.upper()+' Dice',['人工训练标注数量',*METHOD_NAMES.values()])
        compact=[]
        for i,n in enumerate(cfg['counts'],1):
            ws.write_number(i,0,n)
            r=dict(labeled_count=n,dataset=dataset,n_test=expected,mock=cfg['mock'])
            for j,method in enumerate(METHOD_NAMES,1):
                v=score(method,n,dataset);value(ws,i,j,v,percent);r[method]=v
            compact.append(r)
        write_csv(root/(dataset+'_dice.csv'),compact)
    ws=sheet('提升百分点',['数据集','人工训练标注数量',*list(METHOD_NAMES.values())[1:],'实验四减实验二'])
    index=1
    for dataset in DATASETS:
        for n in cfg['counts']:
            ws.write(index,0,dataset);ws.write(index,1,n)
            for j,method in enumerate(list(METHOD_NAMES)[1:],2):
                value(ws,index,j,lookup.get((method,n,dataset),{}).get('delta_baseline_pp'),delta)
            value(ws,index,5,lookup.get(('structure',n,dataset),{}).get('delta_pseudo_pp'),delta);index+=1
    ws=sheet('教师前后',['数据集','人工标注数','人工预热','等步数纯人工继续训练','伪标签与教师联合训练','较预热提升百分点','较纯人工提升百分点'])
    index=1
    for d in DATASETS:
        for n in cfg['counts']:
            warm,base,joint=stage('warmup_'+str(n),d),score('baseline',n,d),score('teacher',n,d)
            ws.write_row(index,0,[d,n])
            for j,v in enumerate([warm,base,joint],2):value(ws,index,j,v,percent)
            value(ws,index,5,None if warm is None or joint is None else 100*(joint-warm),delta)
            value(ws,index,6,None if base is None or joint is None else 100*(joint-base),delta);index+=1
    ws=sheet('预训练前后',['数据集','人工标注数','实验二预训练后','实验二人工微调后','实验四预训练后','实验四人工微调后'])
    index=1
    for d in DATASETS:
        for n in cfg['counts']:
            ws.write_row(index,0,[d,n])
            for j,v in enumerate([stage('pretrain_pseudo',d),score('pseudo',n,d),stage('pretrain_structure',d),score('structure',n,d)],2):value(ws,index,j,v,percent)
            index+=1
    columns=['method','method_name','labeled_count','dataset','seed','mock','n','selected_step','validation_dice',*METRICS,'delta_baseline_pp','delta_pseudo_pp','task_id','metrics_path']
    ws=sheet('完整指标',columns)
    for i,row in enumerate(rows,1):
        for j,key in enumerate(columns):value(ws,i,j,row.get(key),percent if key in METRICS and key!='mcc' else None)
    ws=sheet('阶段指标',['阶段','标注数','数据集','图数','Dice','IoU','clDice','精确率','召回率'])
    for i,row in enumerate(stages,1):
        ws.write_row(i,0,[row['task_id'],row['labeled_count'],row['dataset'],row['n']])
        for j,key in enumerate(['dice','iou','cldice','precision','recall'],4):value(ws,i,j,row[key],percent)
    ws=sheet('任务状态',['任务','类型','标注数','状态','GPU','错误'])
    for i,j in enumerate(plan.get('jobs',[]),1):
        state=read(root/'jobs'/j['id']/'status.json')
        ws.write_row(i,0,[j['id'],j['kind'],j['count'],state.get('state','queued'),state.get('gpu',''),state.get('error','')])
    ws=sheet('实验设计',['项目','实际设置'])
    report=read(root/'data/report.json')
    design=[('随机种子',cfg['seed']),('模拟运行',cfg['mock']),('训练标注档位',str(cfg['counts'])),
            ('FIVES验证图',str(report.get('counts',{}).get('validation'))),
            ('FIVES/DRIVE/STARE测试图',str([report.get('counts',{}).get(d+'_test') for d in DATASETS])),
            ('实际Kaggle配对',report.get('counts',{}).get('kaggle_accepted')),
            ('共同网络',f'RGB U-Net, width={cfg["base_channels"]}, depth={cfg["depth"]}, size={cfg["image_size"]}'),
            ('实验一','人工预热4000步，从预热验证最佳权重继续人工训练4000步'),
            ('实验二','Kaggle全网分割预训练3轮，人工微调8000步'),
            ('实验三','同一人工预热权重，4000步联合训练，每步1张人工图和2对Kaggle，教师真正提供一致性监督'),
            ('实验四','Kaggle分割+骨架+距离预训练3轮，去掉辅助头后人工微调8000步'),
            ('初始化','当前实验随机权重，不加载历史模型。只共享本次预热和预训练权重'),
            ('模型选择','仅FIVES验证集学生Dice，阈值0.5，原图视野内逐图等权'),
            ('测试顺序','全部训练与选模结束后，统一测试固定的FIVES、DRIVE、STARE'),
            ('权重共享','每种伪标签预训练每种子一次，六档标注量分别微调'),
            ('患者身份',report.get('patient_identity',''))]
    for i,(k,v) in enumerate(design,1):ws.write(i,0,k);ws.write(i,1,str(v),wrap);ws.set_row(i,42)
    ws.set_column(1,1,100)
    book.close();tmp.replace(root/'fives_four_methods.xlsx')
    def number(v):return '待完成' if v is None else f'{v*100:.2f}%'
    lines=['# FIVES 少量人工标注与伪标签四方法实验','',f'更新于 {now}（北京时间）','',
           '[Excel完整结果](fives_four_methods.xlsx) · [全部指标CSV](all_metrics.csv) · [阶段指标CSV](stage_metrics.csv)','',
           f'人工训练标注量为 {cfg["counts"]}。固定 {report.get("counts",{}).get("validation","待核验")} 张FIVES验证图。',
           f'实际可用Kaggle配对为 {report.get("counts",{}).get("kaggle_accepted","待核验")} 对。模拟标志为 {cfg["mock"]}。','',
           '四个方法均从当前实验的随机权重开始。实验二和四先做Kaggle预训练，再做人工微调。实验三从实验一相同的人工预热最佳权重出发，加入伪标签和EMA教师一致性监督。','',
           '## 数据与训练流程','',
           '- FIVES官方600张训练图固定取20张验证，其余580张按A/D/G/N文件类别均衡、嵌套抽取4/8/16/32/64/580张。类别和图片身份写入data/清单。未取得可验证患者ID，划分单位为图像。',
           '- FIVES官方200张测试、DRIVE公开训练部分20张和STARE-AH 20张均只做测试。DRIVE、STARE人工标注没有参与预热、微调或选模。',
           '- Kaggle使用已有合格原图与离线伪标签，重新核验哈希，并与全部FIVES/DRIVE/STARE原图做SHA256及64位pHash去重。缓存是统一的双线性RGB缩放与最近邻掩膜缩放，原图保留。',
           '- 实验一先用人工图预热4000步，再从预热验证最佳权重重建优化器，继续人工训练4000步。实验三使用同一权重、同一人工采样与学习率继续4000步，每步另取2对Kaggle。两组均将第0步作为候选，防止强制使用退化结果。',
           '- 实验二、四各自预训练3轮，权重在六档标注量之间共享。两者人工微调均为8000步，编码器学习率3e-5，其他参数1e-4。实验四只在预训练中加入0.2倍骨架、0.1倍距离图损失，人工微调保留主网络和分割头。',
           '- 实验三使用人工损失 + 0.2×可靠性加权伪标签损失 + 逐渐升至0.1的一致性损失。教师EMA衰减0.99，置信阈值0.9。教师与离线标签一致的可信像素权重1，其他像素保留0.25权重。一致性对可靠前景/背景分别归一化。',
           '- 所有模型只以FIVES验证集的学生Dice选模。全部训练结束后才评估三个测试集和阶段权重，固定阈值0.5，在原图视野内逐图等权计算十项指标。','']
    for d in DATASETS:
        title=DATASETS[d] if not cfg['mock'] else d+'（模拟测试）'
        lines += [f'## {title} 的测试 Dice','',
                  '| 人工训练标注数 | 实验一·纯人工 | 实验二·伪标签预训练 | 实验三·教师学生联合 | 实验四·结构预训练 |',
                  '|---|---:|---:|---:|---:|']
        for n in cfg['counts']:lines.append('| '+str(n)+' | '+' | '.join(number(score(m,n,d)) for m in METHOD_NAMES)+' |')
        lines += ['',f'### {d} 相对同档纯人工基线的提升（百分点）','',
                  '| 人工标注数 | 实验二 − 实验一 | 实验三 − 实验一 | 实验四 − 实验一 | 实验四 − 实验二 |',
                  '|---|---:|---:|---:|---:|']
        for n in cfg['counts']:
            ds=[lookup.get((m,n,d),{}).get('delta_baseline_pp') for m in ('pseudo','teacher','structure')]
            ds.append(lookup.get(('structure',n,d),{}).get('delta_pseudo_pp'))
            lines.append('| '+str(n)+' | '+' | '.join('待完成' if v is None else f'{v:+.2f}' for v in ds)+' |')
        lines += ['']
    lines += ['## 人工预热与教师联合训练的阶段比较','',
              '| 数据集 | 人工标注数 | 预热后 | 继续纯人工后 | 加伪标签与教师后 |',
              '|---|---:|---:|---:|---:|']
    for d in DATASETS:
        for n in cfg['counts']:lines.append('| '+d+' | '+str(n)+' | '+' | '.join(number(v) for v in [stage('warmup_'+str(n),d),score('baseline',n,d),score('teacher',n,d)])+' |')
    lines += ['','## 运行与文件','',
              '每个jobs/子目录保留配置、console.log、断点、选中学生和训练曲线。evaluate_目录保存三个数据集的逐图指标、原图概率、二值掩膜、叠加图与误差图。绿色为真阳性，红色为漏检，蓝色为误检。',
              'Excel中的“教师前后”和“预训练前后”保留阶段对比，缺项留空。每个种子只有一次正式训练，表中不表示多种子平均值。','']
    (root/'README.md.tmp').write_text('\n'.join(lines),encoding='utf-8');(root/'README.md.tmp').replace(root/'README.md')
    atomic_json(root/'report_status.json',dict(final_rows=len(rows),stage_rows=len(stages),updated_at=now))
    if len(rows)==len(cfg['counts'])*len(METHOD_NAMES)*3:
        render_comparisons(root,cfg,lookup)
        render_curve(root,cfg,lookup)
    return root/'fives_four_methods.xlsx'


def render_comparisons(root,cfg,lookup):
    """Fixed first four test IDs, identical cases across all methods and counts."""
    from PIL import Image,ImageOps,ImageDraw
    import numpy as np
    data=read(root/'data/prepared.json')
    for d in DATASETS:
        cases=sorted(read_jsonl(data['paths'][d+'_test']),key=lambda r:r['sample_id'])[:4]
        for count in cfg['counts']:
            output=root/'comparisons'/f'{d}_{count}.png'
            if output.exists():continue
            tile=256;canvas=Image.new('RGB',(6*tile,len(cases)*(tile+28)+32),'white');draw=ImageDraw.Draw(canvas)
            for i,name in enumerate(['Image','Manual GT','1 Human','2 Pseudo','3 Teacher','4 Structure']):draw.text((i*tile+8,8),name,fill='black')
            for r,row in enumerate(cases):
                files=[row['image_path'],row['gt_mask_path']]
                for m in METHOD_NAMES:files.append(str(root/'jobs'/('evaluate_'+lookup[m,count,d]['task_id'])/d/(row['sample_id']+'.mask.png')))
                for c,path in enumerate(files):
                    with Image.open(path) as im:im=ImageOps.contain(im.convert('RGB'),(tile,tile))
                    canvas.paste(im,(c*tile,32+r*(tile+28)))
                draw.text((8,32+r*(tile+28)+tile),row['sample_id'],fill='black')
            output.parent.mkdir(parents=True,exist_ok=True);canvas.save(output)


def render_curve(root,cfg,lookup):
    from PIL import Image,ImageDraw,ImageFont
    import math
    image=Image.new('RGB',(1200,1140),'white');draw=ImageDraw.Draw(image)
    try:font=ImageFont.truetype('DejaVuSans.ttf',18)
    except OSError:font=ImageFont.load_default()
    colors=['#364b63','#168b9b','#c76d16','#8856b3']
    for index,d in enumerate(DATASETS):
        top=index*380+45;left,right=90,1150;bottom=top+255
        draw.text((left,top-35),d.upper()+' - Dice vs manually labelled training images',fill='black',font=font)
        for i in range(6):
            y=bottom-i*255/5
            draw.line((left,y,right,y),fill='#dfe5eb')
            draw.text((15,y-10),f'{i*20}%',fill='black',font=font)
        lo,hi=math.log2(min(cfg['counts'])),math.log2(max(cfg['counts']))
        for n in cfg['counts']:
            x=left+(math.log2(n)-lo)/(hi-lo or 1)*(right-left)
            draw.text((x-12,bottom+8),str(n),fill='black',font=font)
        for j,method in enumerate(METHOD_NAMES):
            points=[]
            for n in cfg['counts']:
                value=lookup.get((method,n,d),{}).get('dice')
                if value is None:continue
                x=left+(math.log2(n)-lo)/(hi-lo or 1)*(right-left);y=bottom-value*255
                points.append((x,y));draw.ellipse((x-4,y-4,x+4,y+4),fill=colors[j])
            if len(points)>1:draw.line(points,fill=colors[j],width=3)
            draw.text((left+j*260,bottom+45),['1 Human','2 Pseudo','3 Teacher','4 Structure'][j],fill=colors[j],font=font)
    image.save(root/'label_count_dice.png')
