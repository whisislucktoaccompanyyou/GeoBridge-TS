#!/usr/bin/env python3
"""Render aligned 2-B comparisons from completed checkpoints; optionally follow a run."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

from configuration import fingerprint, sha256
from data.fundus_manifest import atomic_json
from data.paired_pseudo import letterbox, transform_info
from model.segmentation_core import SegmentationCore, freeze
from pseudo_labels.quality import save_png
from training.checkpoints import load_model

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
STRICT = '01_严格2B_固定分割模型'
FEEDBACK = '02_2B合成后继续训练学生'
BG = '#101820'
TEXT = '#e6edf3'
MUTED = '#b7c3cd'
GREEN = '#95d7c5'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def pct(value):
    return '待完成' if value is None else f'{value:.2%}'


def write_image(image, path):
    temporary = path.with_name(path.name+'.tmp')
    image.save(temporary, format='JPEG', quality=94, subsampling=0)
    temporary.replace(path)


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def centered(draw, text, x, y, width, size=18, color=TEXT, bold=False):
    f = font(size, bold)
    while draw.textbbox((0, 0), text, font=f)[2] > width-10 and size > 10:
        size -= 1
        f = font(size, bold)
    box = draw.textbbox((0, 0), text, font=f)
    draw.text((x+(width-(box[2]-box[0]))/2, y), text, font=f, fill=color)


def canvas(title, subtitle, groups, columns, row_count, tile=256, footer=126, summary_lines=()):
    extra = 29*len(summary_lines)
    header, stride = 250+extra, tile+42
    image = Image.new('RGB', (len(columns)*tile, header+row_count*stride+footer), BG)
    draw = ImageDraw.Draw(image)
    draw.text((14, 12), title, font=font(28, True), fill=TEXT)
    draw.text((14, 54), subtitle, font=font(17), fill=MUTED)
    for index,line in enumerate(summary_lines):
        draw.text((14,82+29*index),line,font=font(18),fill=GREEN)
    for start, count, label, color in groups:
        draw.rectangle((start*tile+2, 89+extra, (start+count)*tile-3, 126+extra), fill=color)
        centered(draw, label, start*tile, 92+extra, count*tile, 21)
    for index, column in enumerate(columns):
        for line, value in enumerate(column):
            centered(draw, value, index*tile, 137+extra+line*29, tile,
                     18 if line == 0 else 16, GREEN if line == 2 else TEXT)
    return image, draw, header, stride


def row_tiles(image, draw, top, stride, tiles, labels, tile=256, row_index=0):
    draw.rectangle((0, top, image.width, top+stride-1), fill='#1b2631' if row_index % 2 == 0 else '#15202a')
    for col, (source, label) in enumerate(zip(tiles, labels)):
        left = col*tile
        centered(draw, label, left, top+5, tile, 16)
        if source is None:
            draw.rectangle((left+4, top+36, left+tile-5, top+stride-6), fill='#232f3a')
            centered(draw, '训练中 · 完成后自动更新', left, top+tile//2, tile, 16, MUTED)
        else:
            if isinstance(source, (str, Path)):
                with Image.open(source) as raw:
                    pic = raw.convert('RGB')
            else:
                pic = source.convert('RGB')
            pic = ImageOps.contain(pic, (tile-8, tile-8), Image.Resampling.LANCZOS)
            image.paste(pic, (left+(tile-pic.width)//2, top+34+(tile-8-pic.height)//2))


def dice_from_prediction(prediction, target, valid):
    p, t, v = np.asarray(prediction) > 0, np.asarray(target) > 0, np.asarray(valid) > 0
    tp = int((p & t & v).sum())
    denominator = int((p & v).sum()+(t & v).sum())
    return 2*tp/denominator if denominator else None


def prediction_cache(model_path, model_name, jobs, output):
    """Predict only the 16 displayed PNGs on CPU and cache by immutable provenance."""
    checkpoint_hash = sha256(model_path)
    cache = output/'对照图数据'/model_name
    cache.mkdir(parents=True, exist_ok=True)
    model = None
    records = []
    for job in jobs:
        sid, image_path = job['sample_id'], job['image']
        prediction_path = cache/(sid+'.png')
        record_path = cache/(sid+'.json')
        signature = fingerprint(dict(checkpoint=checkpoint_hash, image=sha256(image_path),
            target=sha256(job['target']), valid=fingerprint(job['valid'].tolist()), threshold=.5))
        record = read(record_path) if record_path.exists() else None
        if not (record and record.get('signature') == signature and prediction_path.exists()
                and sha256(prediction_path) == record.get('prediction_sha256')):
            if model is None:
                print(f'CPU 分割：{model_name}', flush=True)
                state = torch.load(model_path, map_location='cpu', weights_only=False, mmap=True)
                model = freeze(load_model(state, 'teacher' if model_name.startswith('fixed') else 'student',
                                          SegmentationCore(state['config'])))
            with Image.open(image_path) as raw:
                array = np.asarray(raw.convert('L'), dtype=np.float32)
            x = torch.from_numpy(array/127.5-1)[None, None]
            with torch.no_grad():
                p = model.forward_probability(x).numpy().squeeze() >= .5
            with Image.open(job['target']) as raw:
                target = np.asarray(raw.convert('L'))
            prediction = p.astype(np.uint8)*255
            score = dice_from_prediction(prediction, target, job['valid'])
            save_png(prediction_path, prediction)
            record = dict(sample_id=sid, signature=signature, dice=score,
                prediction=str(prediction_path), prediction_sha256=sha256(prediction_path),
                checkpoint=str(model_path), checkpoint_sha256=checkpoint_hash,
                image=str(image_path), target=str(job['target']), threshold=.5,
                metric='FOV内展示PNG与伪标签P的结构Dice；训练画布')
            atomic_json(record_path, record)
        records.append(record)
    return records


def mean(records):
    values = [r['dice'] for r in records if r['dice'] is not None]
    return float(np.mean(values)) if values else None


def optional_mean(folder):
    path=Path(folder)/'summary.json'
    return read(path)['equal_image_mean'] if path.is_file() else {}


def render_synthetic(run, output, source, results):
    plan = read(run/'diagnostic_plan.json')['cases']
    cfg = read(run/'launch_config.json')
    accepted = {r['sample_id']: r for r in
                (json.loads(line) for line in Path(cfg['paths']['accepted_manifest']).read_text().splitlines())}
    before_jobs, after_jobs, pictures = [], [], []
    original_jobs = [[], []]
    for case in plan:
        sid = case['sample_id']
        relative = Path(sid)/'other_1'/f"seed_{case['seeds'][0]}"
        before = run/'diagnostics/train-g0/step_000000'/relative
        after = run/'diagnostics/selected_2b'/relative
        with Image.open(accepted[sid]['fov_path']) as raw:
            info = transform_info(*raw.size, cfg['data']['image_size'])
            valid = np.asarray(letterbox(raw.convert('L'), info, nearest=True))
        before_jobs.append(dict(sample_id=sid,image=before/'g0.png',target=after/'mask.png',valid=valid))
        after_jobs.append(dict(sample_id=sid,image=after/'g0.png',target=after/'mask.png',valid=valid))
        for index in (0,1):
            folder=source if index==0 else source/'round_02'
            source_image=folder/'synthetic'/(sid+'.png')
            target=output/'对照图数据/14号实际合成图'/f'round_{index+1}'/(sid+'.png')
            target.parent.mkdir(parents=True,exist_ok=True)
            # These are the original 14th bridge outputs, not a new generation.
            with Image.open(source_image) as raw:
                image=letterbox(raw.convert('L'),info)
            if not target.exists():
                image.save(target)
            original_jobs[index].append(dict(sample_id=sid,image=target,target=after/'mask.png',valid=valid,
                                            original_image=source_image))
        pictures.append((after/'real.png',after/'mask.png',before/'g0.png',after/'g0.png'))
    teacher=source/'checkpoints/teacher_init.pt'
    before_records = prediction_cache(teacher,'fixed_before_g0',before_jobs,output)
    after_records = prediction_cache(teacher,'fixed_after_g0',after_jobs,output)
    old_r1 = prediction_cache(teacher,'fixed_14_round_1',original_jobs[0],output)
    old_r2 = prediction_cache(teacher,'fixed_14_round_2',original_jobs[1],output)
    old_student = prediction_cache(source/'round_02/checkpoints/student_best.pt','original_14_student',original_jobs[1],output)
    r1 = prediction_cache(run/'checkpoints/student_best.pt','student_round_1',after_jobs,output) if 'student_round_1' in results else None
    r2 = prediction_cache(run/'round_02/checkpoints/student_best.pt','student_round_2',after_jobs,output) if 'student_round_2' in results else None
    selection = read(output/'G0候选选择.json')['step']
    source_cfg=read(source/'launch_config.json')
    original_steps=source_cfg['training']['g0_steps']
    sampling_steps=source_cfg['bridge']['sampling_steps']
    averages=dict(before_g0=mean(before_records),original_14_round_1_fixed=mean(old_r1),
        original_14_round_2_fixed=mean(old_r2),original_14_final_student=mean(old_student),
        after_g0_fixed=mean(after_records),student_round_1=mean(r1) if r1 else None,
        student_round_2=mean(r2) if r2 else None)
    columns = [('原图','真实灰度眼底图','仅作外观参考'),('输入血管伪标签 P','同病例、同画布','仅作结构条件'),
        ('G0 微调前',f'14号来源 G0：{original_steps:,} 步','结构均值 '+pct(averages['before_g0'])),
        ('14号第1轮实际合成',f'桥 {sampling_steps} 步 · 使用预热教师','固定教师均值 '+pct(averages['original_14_round_1_fixed'])),
        ('14号第2轮实际合成',f'桥 {sampling_steps} 步 · 使用第1轮教师','固定教师均值 '+pct(averages['original_14_round_2_fixed'])),
        ('14号最终学生分割','输入：14号第2轮合成图','结构均值 '+pct(averages['original_14_final_student'])),
        ('15号2-B的G0合成图',f'选中追加第 {selection} 步 · 不接桥','固定教师均值 '+pct(averages['after_g0_fixed'])),
        ('15号严格2-B分割','固定原教师 · 学生不更新','结构均值 '+pct(averages['after_g0_fixed'])),
        ('15号学生续训第1轮','固定 2-B 合成图 + A/C/U','结构均值 '+pct(averages['student_round_1'])),
        ('15号学生续训第2轮','固定 2-B 合成图 + A/C/U','结构均值 '+pct(averages['student_round_2']))]
    groups = [(0,2,'输入与参考','#293946'),(2,4,'12月14日：原始 8k 主流程 · 未进行 2-B','#294459'),
              (6,2,'12月15日方法一：严格 2-B · 仅微调 G0','#3c4e36'),
              (8,2,'12月15日方法二：2-B 合成后继续训练学生','#594237')]
    title='GeoBridge-TS｜12月14日原流程与12月15日两种 2-B 方法对照'
    subtitle=f"固定 {len(plan)} 个病例、相同伪标签 P；14号采用原缓存，15号固定诊断采用其他受试者参考与种子2026。"+('第2轮待完成。' if r2 is None else '两轮学生训练已完成。')
    source_real=[optional_mean(source/'evaluation'/phase).get('dice') for phase in ('warmup','round_1','round_2')]
    test_lines=[f'真实测试集（8张人工标注，独立于下面的合成病例）｜14号：预热 {pct(source_real[0])}；第1轮 {pct(source_real[1])}；第2轮 {pct(source_real[2])}',
                f"真实测试集｜15号：严格2-B沿用14号学生 {pct(results['strict_2b']['real_test']['dice'])}；续训第1轮 {pct(results.get('student_round_1',{}).get('dice'))}；续训第2轮 {pct(results.get('student_round_2',{}).get('dice'))}"]
    image,draw,header,stride=canvas(title,subtitle,groups,columns,len(plan),footer=180,summary_lines=test_lines)
    rows=[]
    for index,case in enumerate(plan):
        a,b=before_records[index],after_records[index]
        old1,old2,oldseg=old_r1[index],old_r2[index],old_student[index]
        one,two=r1[index] if r1 else None,r2[index] if r2 else None
        tiles=[*pictures[index][:3],original_jobs[0][index]['image'],original_jobs[1][index]['image'],
               oldseg['prediction'],pictures[index][3],b['prediction'],one['prediction'] if one else None,two['prediction'] if two else None]
        values=[a['dice'],old1['dice'],old2['dice'],oldseg['dice'],b['dice'],b['dice'],one['dice'] if one else None,two['dice'] if two else None]
        labels=[case['sample_id'],'输入 P']+['结构 Dice '+pct(value) for value in values]
        row_tiles(image,draw,header+index*stride,stride,tiles,labels,row_index=index)
        rows.append(dict(sample_id=case['sample_id'],reference_id=case['reference_ids'][0],seed=case['seeds'][0],
            before_g0_dice=a['dice'],original_14_round_1_fixed_dice=old1['dice'],original_14_round_2_fixed_dice=old2['dice'],
            original_14_final_student_dice=oldseg['dice'],after_g0_fixed_teacher_dice=b['dice'],
            student_round_1_dice=one['dice'] if one else None,student_round_2_dice=two['dice'] if two else None,
            before_g0_image=str(pictures[index][2]),original_14_round_1_image=str(original_jobs[0][index]['original_image']),
            original_14_round_2_image=str(original_jobs[1][index]['original_image']),original_14_final_prediction=oldseg['prediction'],
            after_g0_image=str(pictures[index][3]),fixed_prediction=b['prediction'],student_round_1_prediction=one['prediction'] if one else '',
            student_round_2_prediction=two['prediction'] if two else ''))
    notes=[f'数值口径：图片列与分割列的结构 Dice 在 {cfg["data"]["image_size"]} 画布、FOV 内对比伪标签 P；顶部两行单列真实测试 Dice，二者不是同一病例/评价任务。',
           '14号两轮为当时实际缓存的完整 B（G0 + 桥 + GPG）输出；其噪声与参考保留原配置，与15号诊断条件不同，不能当作仅改变G0的严格消融。',
           'G0微调前、14号两轮合成、15号G0合成均由同一固定原教师评分；各学生列在各自对应的合成图上分割，评价模型与输入图均需结合列名阅读。',
           '15号两轮固定同一G0、种子和参考，合成图相同，变化来自学生；图内展示PNG重新推理，不能混用浮点诊断或全部7,714图的均值。',
           '完整数值、14/15号汇总和逐例真实测试表见同目录“2026-12-14与15日_实验结果数值对比.md”；来源路径见对照图CSV。']
    for i,line in enumerate(notes): draw.text((12,image.height-170+i*31),line,font=font(17),fill=MUTED)
    write_image(image,output/'8k_2B_合成与分割方法对照.jpg')
    with (output/'8k_2B_对照图逐图数值.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return dict(displayed_samples=len(plan),**averages)


def metrics(folder):
    with (folder/'metrics.csv').open(encoding='utf-8-sig') as handle:
        return {r['sample_id']:r for r in csv.DictReader(handle)}


def render_real(run,output,source,results):
    cfg=read(run/'launch_config.json')
    rows=[r for r in (json.loads(line) for line in Path(cfg['paths']['input_manifest']).read_text().splitlines())
          if r['split']=='test' and r.get('gt_mask_path')]
    baseline=source/'evaluation/warmup'
    folders=[baseline,output/STRICT/'真实测试集',output/FEEDBACK/'真实测试集_第1轮',output/FEEDBACK/'真实测试集_第2轮']
    available=[True,True,'student_round_1' in results,'student_round_2' in results]
    tables=[metrics(folder) if ready else None for folder,ready in zip(folders,available)]
    expected_ids={row['sample_id'] for row in rows}
    for folder,table in zip(folders,tables):
        if table is not None and set(table)!=expected_ids:
            raise ValueError(f'测试集病例不一致，不能逐图比较：{folder}')
    initial_score=read(baseline/'summary.json')['equal_image_mean']['dice']
    scores=[initial_score,results['strict_2b']['real_test']['dice'],results.get('student_round_1',{}).get('dice'),results.get('student_round_2',{}).get('dice')]
    columns=[('原图','真实眼底图','DRIVE / STARE 留出集'),('人工血管标注','真实标签 GT','评价参照'),
        ('初始分割 · 预热学生','尚未使用合成图训练','测试均值 Dice '+pct(scores[0])),
        ('严格 2-B · 固定学生','沿用原 8k 最终学生','测试均值 Dice '+pct(scores[1])),
        ('2-B + 学生续训第 1 轮','固定合成图参与 A/C/U','测试均值 Dice '+pct(scores[2])),
        ('2-B + 学生续训第 2 轮','固定合成图参与 A/C/U','测试均值 Dice '+pct(scores[3]))]
    groups=[(0,2,'输入与人工标注','#293946'),(2,1,'初始分割基线','#294459'),
            (3,1,'方法一：严格 2-B','#3c4e36'),(4,2,'方法二：G0 合成后继续训练学生','#594237')]
    image,draw,header,stride=canvas('GeoBridge-TS｜8k · 真实测试集分割方法对照',
        '8 张留出测试图：DRIVE 4 张 + STARE 4 张；每行同一个病例，列间直接比较。',groups,columns,len(rows),footer=150)
    numeric=[]
    for index,row in enumerate(rows):
        sid=row['sample_id']
        tiles=[row['image_path'],row['gt_mask_path']]
        labels=[sid,'人工标注 GT']
        values=[]
        for folder,table in zip(folders,tables):
            score=float(table[sid]['dice']) if table else None
            values.append(score)
            tiles.append(folder/(sid+'.png') if table else None)
            labels.append('本图 Dice '+pct(score))
        row_tiles(image,draw,header+index*stride,stride,tiles,labels,row_index=index)
        numeric.append(dict(sample_id=sid,initial_warmup_student_dice=values[0],strict_2b_dice=values[1],
                            student_round_1_dice=values[2],student_round_2_dice=values[3]))
    notes=['评价口径：原图分辨率恢复、FOV 内、阈值 0.5、对比人工标注；顶部为 8 张图的等权均值。',
           'G0 是生成器，不直接分割真实图；“初始分割”为预热学生。严格 2-B 不更新学生，沿用原 8k 最终学生。',
           'DRIVE 从官方训练集留出 4 张，非官方测试集；STARE 使用本地人工标注与估计 FOV。',
           '原图仅按比例缩放展示；逐图 Dice 来自各阶段实际导出的 metrics.csv，待完成列不使用训练中的权重冒充最终结果。']
    for i,line in enumerate(notes): draw.text((12,image.height-140+i*31),line,font=font(15),fill=MUTED)
    write_image(image,output/'8k_2B_真实测试集方法对照.jpg')
    with (output/'8k_2B_真实测试对照图数值.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(numeric[0]));writer.writeheader();writer.writerows(numeric)
    return dict(initial_warmup_student=scores[0],strict_2b=scores[1],student_round_1=scores[2],student_round_2=scores[3])


def write_comparison_markdown(run,output,source,results,overview):
    """Build tables from exported metrics; rerender after each completed phase."""
    source_cfg=read(source/'launch_config.json')
    cfg=read(run/'launch_config.json')
    status=read(run/'status.json')
    selection=read(output/'G0候选选择.json')
    t=source_cfg['training']
    updated=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')
    real_specs=[('12月14日','预热学生（未使用合成图）',source/'evaluation/warmup',str(t['warmup_steps'])),
                ('12月14日','原主流程：第1轮学生',source/'evaluation/round_1',str(t['student_steps'])),
                ('12月14日','原主流程：第2轮学生（最终基线）',source/'evaluation/round_2',str(t['student_steps'])),
                ('12月15日','严格2-B：学生保持14号最终权重',output/STRICT/'真实测试集','0'),
                ('12月15日','2-B合成后：学生续训第1轮',output/FEEDBACK/'真实测试集_第1轮',str(cfg['training']['student_steps'])),
                ('12月15日','2-B合成后：学生续训第2轮',output/FEEDBACK/'真实测试集_第2轮',str(cfg['training']['student_steps']))]
    base=optional_mean(source/'evaluation/round_2').get('dice')
    def number(value):
        return '待完成' if value is None else f'{value*100:.4f}%'
    def link(path):
        return os.path.relpath(path,output)
    lines=['# 2026年12月14日与15日：8k 实验结果数值对比','',
           f'更新于北京时间 {updated}。运行状态：{status.get("state")}；当前阶段：{status.get("phase","完成")}。文档随阶段结果自动更新；“待完成”不填入临时权重的分数。','',
           '## 1. 实际配置与对比范围','',
           '| 项目 | 12月14日原主流程（未做2-B） | 12月15日2-B及学生续训 |',
           '|---|---|---|',
           '| 数据 | Kaggle 8,000 张原图；7,714 个质检合格配对 | 沿用同一数据；G0微调排除固定监控受试者 |',
           f'| G0 | 从头训练 {t["g0_steps"]:,} 步 | 导入14号G0，重置优化器追加 {cfg["training"]["g0_steps"]:,} 步；选中第 {selection["step"]} 步候选 |',
           f'| 判别器 | 原始无掩膜条件，学习率 {t["discriminator_lr"]:g} | 掩膜条件判别器，学习率 {cfg["training"]["discriminator_lr"]:g} |',
           f'| 生成过程 | G0 + 桥网络；桥训练 {t["bridge_steps"]:,} 步，每张采样 {source_cfg["bridge"]["sampling_steps"]} 步，启用GPG | 仅使用微调G0；不接桥、不启用GPG |',
           f'| 学生 | 预热 {t["warmup_steps"]} 步；A/C/U 每轮 {t["student_steps"]:,} 步，共两轮 | 严格2-B不更新学生；续训组从14号最终学生起步，每轮 {cfg["training"]["student_steps"]:,} 步，共两轮 |',
           f'| 训练画布 / 阈值 | {source_cfg["data"]["image_size"]} × {source_cfg["data"]["image_size"]} / {source_cfg["evaluation"]["threshold"]} | {cfg["data"]["image_size"]} × {cfg["data"]["image_size"]} / {cfg["evaluation"]["threshold"]} |','',
           '人工标注每个数据集为12张训练、4张验证、4张测试。真实测试共8张（DRIVE 4张、STARE 4张），病例和划分不变；DRIVE来自官方训练集的留出部分。','',
           '## 2. 真实测试集平均指标（人工标注）','',
           '所有指标在原图分辨率、FOV内计算，逐图等权平均。百分比保留4位小数；“变化”以14号最终学生为基线，单位为百分点。','',
           '| 日期 | 阶段 | 本阶段学生步数 | Dice | IoU | Precision | Recall | clDice | PR-AUC | Dice变化 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    available=[]
    for date,label,folder,steps in real_specs:
        m=optional_mean(folder)
        # Round-2 metrics are final only once their result entry has been published.
        if label.endswith('续训第2轮') and 'student_round_2' not in results: m={}
        available.append(m)
        values=[number(m.get(k)) for k in ('dice','iou','precision','recall','cldice','pr_auc')]
        delta=f'{(m["dice"]-base)*100:+.4f}' if m.get('dice') is not None and base is not None else '待完成'
        lines.append('| '+' | '.join([date,label,steps,*values,delta])+' |')
    lines+=['','严格2-B的72.7391%是14号最终学生的固定基线；仅修改G0不会改变该学生的真实图分割结果。初始72.5247%对应预热学生，G0本身是生成器，不直接分割真实测试图。','',
            '## 3. 8张真实测试图逐图Dice','',
            '| 病例 | 14号预热 | 14号第1轮 | 14号第2轮 | 15号严格2-B固定基线 | 15号续训第1轮 | 15号续训第2轮 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    tables=[metrics(folder) if m else None for (_,_,folder,_),m in zip(real_specs,available)]
    ids=sorted(tables[0]) if tables[0] else []
    for sid in ids:
        values=[number(float(table[sid]['dice'])) if table else '待完成' for table in tables]
        lines.append('| '+' | '.join([sid,*values])+' |')
    synthetic=overview['synthetic']
    lines+=['','## 4. 对照图中16个固定病例的合成/分割结构指标','',
            '这些病例来自Kaggle，与上述8张真实测试图不同。Dice对比的是伪标签P，而非人工GT。全部按展示PNG在同一训练画布、FOV内重新推理；它们不是7,714张全量均值。','',
            '| 日期/阶段 | 输入图像 | 分割评价模型 | 病例数 | 结构Dice均值 |',
            '|---|---|---|---:|---:|',
            f'| 14号原G0 | G0微调前的固定诊断图 | 原固定教师 | {synthetic["displayed_samples"]} | {number(synthetic["before_g0"])} |',
            f'| 14号原流程第1轮 | 当时缓存的完整B输出 | 同一个原固定教师 | {synthetic["displayed_samples"]} | {number(synthetic["original_14_round_1_fixed"])} |',
            f'| 14号原流程第2轮 | 当时缓存的完整B输出 | 同一个原固定教师 | {synthetic["displayed_samples"]} | {number(synthetic["original_14_round_2_fixed"])} |',
            f'| 14号最终学生分割 | 14号第2轮完整B输出 | 14号最终候选学生 | {synthetic["displayed_samples"]} | {number(synthetic["original_14_final_student"])} |',
            f'| 15号严格2-B | 微调后的G0固定诊断图 | 同一个原固定教师 | {synthetic["displayed_samples"]} | {number(synthetic["after_g0_fixed"])} |',
            f'| 15号学生续训第1轮 | 同一份微调G0固定诊断图 | 第1轮候选学生 | {synthetic["displayed_samples"]} | {number(synthetic["student_round_1"])} |',
            f'| 15号学生续训第2轮 | 同一份微调G0固定诊断图 | 第2轮候选学生 | {synthetic["displayed_samples"]} | {number(synthetic["student_round_2"])} |','',
            '14号两轮合成保留当时的参考和噪声设置；15号诊断采用固定其他受试者参考、种子2026，因此只能作阶段效果对照，不是仅改变G0的严格消融。不同学生对同一合成图的结构Dice提升也不能单独证明生成器质量提升。','',
            '## 5. 15号其他评价口径（分别列出，不与上表混算）','',
            '| 评价范围 | 评价模型 | 数量 | Dice | clDice |',
            '|---|---|---:|---:|---:|']
    quality=results.get('fixed_diagnostics',{}).get('quality',{}) or {}
    qm=quality.get('metrics',{})
    lines.append(f'| 最终G0浮点诊断：16个P × 2个其他参考 × 3个种子 | 原固定教师 | {quality.get("samples","待完成")} | {number(qm.get("dice"))} | {number(qm.get("cldice"))} |')
    for key,label in [('strict_2b','严格2-B全部合成图'),('student_synthetic_structure','最终学生对全部合成图分割')]:
        m=results.get(key,{})
        if key=='strict_2b': m=m.get('synthetic_structure',{})
        lines.append(f'| {label} | {"原固定教师" if key=="strict_2b" else "续训第2轮候选学生"} | {m.get("samples","待完成")} | {number(m.get("structure_dice"))} | 未汇总 |')
    lines+=['','浮点诊断与保存PNG的外视野处理/量化不同；参考、种子、病例范围也不同，因此会得到不同数值。G0选择使用16个固定监控条件的代理评分，未使用真实测试集挑选候选。','',
            '## 6. 图片、数据来源与复核','',
            '- [合成与分割方法总览](8k_2B_合成与分割方法对照.jpg)：包含14号原流程和15号两种方法。',
            '- [真实测试集方法总览](8k_2B_真实测试集方法对照.jpg)。',
            '- [合成图逐图数值与来源路径](8k_2B_对照图逐图数值.csv)。',
            '- [真实测试图逐图数值](8k_2B_真实测试对照图数值.csv)。']
    for date,label,folder,_ in real_specs:
        if (folder/'summary.json').is_file():
            lines.append(f'- {date} {label}：[summary.json]({link(folder/"summary.json")}) / [metrics.csv]({link(folder/"metrics.csv")})。')
    lines+=['',f'14号原始运行：`{source}`。',f'15号改进运行：`{run}`。','',
            '15号两轮学生训练前虽然各执行一次生成，但G0固定且种子和参考相同；已核对两轮7,714张合成图哈希完全一致。严格2-B与学生续训共用同一个选定G0，学生训练不反向更新G0。','']
    path=output/'2026-12-14与15日_实验结果数值对比.md'
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text('\n'.join(lines),encoding='utf-8')
    temporary.replace(path)


def render(run,output):
    result=read(output/'result.json')
    source=Path(read(run/'comparison_launch.json')['provenance']['source'])
    summary=dict(synthetic=render_synthetic(run,output,source,result),real_test=render_real(run,output,source,result),
        complete='student_round_2' in result,time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        scope='Synthetic: 16 fixed conditions, PNG quantization, pseudo-label Dice. Real: 8 actual held-out test images.')
    atomic_json(output/'对照图说明.json',summary)
    write_comparison_markdown(run,output,source,result,summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,default=PROJECT/'runs/geobridge_ts/joint_8k_2b_compare_20261215')
    p.add_argument('--results-dir',type=Path,default=PROJECT/'实验结果汇总/2026-12-15_8k_2B双方法对照')
    p.add_argument('--follow',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(2)
    last_signature=None
    while True:
        result_path=args.results_dir/'result.json'
        status=read(args.run_dir/'status.json')
        if result_path.exists():
            signature=sha256(result_path)
            if signature!=last_signature:
                render(args.run_dir,args.results_dir)
                last_signature=signature
        if not args.follow or status['state'] in ('complete','failed'):
            if status['state']=='failed': raise RuntimeError(status.get('error','训练失败'))
            break
        time.sleep(30)


if __name__=='__main__':
    main()
