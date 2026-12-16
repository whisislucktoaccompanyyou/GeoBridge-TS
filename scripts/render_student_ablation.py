#!/usr/bin/env python3
"""Render same-case validation masks from S0/S1/S2 best and final checkpoints."""
import argparse
import csv
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

from configuration import fingerprint, sha256
from data.fundus_manifest import atomic_json
from data.paired_pseudo import load_sample, restore_probability
from model.segmentation_core import SegmentationCore, freeze
from pseudo_labels.quality import save_png
from training.checkpoints import load_model
from training.evaluation import segmentation_metrics

BG, TEXT, MUTED, ACCENT = '#101820', '#e6edf3', '#b7c3cd', '#95d7c5'
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
METHODS = {'baseline': '预热基线｜仅人工监督', 'S0': 'S0｜仅人工监督 A',
           'S1': 'S1｜人工 A + 合成 C', 'S2': 'S2｜人工 A + 合成 C + 未标注 U'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def text(draw, value, x, y, width, size=21, color=TEXT, bold=False):
    while size > 12 and draw.textbbox((0, 0), value, font=font(size, bold))[2] > width:
        size -= 1
    draw.text((x, y), value, fill=color, font=font(size, bold))


def dataset(row):
    if row['sample_id'].startswith('drive_'):
        return 'DRIVE'
    if row['sample_id'].startswith('stare_'):
        return 'STARE'
    raise ValueError('仅支持已登记的DRIVE/STARE验证图')


@torch.no_grad()
def predict(spec, rows, output, device, by_model):
    state = torch.load(spec['checkpoint'], map_location='cpu', weights_only=False, mmap=True)
    model_hash = state['model_fingerprints']['student']
    spec.update(model_fingerprint=model_hash, checkpoint_sha256=sha256(spec['checkpoint']))
    if model_hash in by_model:
        spec['predictions'] = by_model[model_hash]
        return
    folder = output/'逐图预测'/spec['key']
    folder.mkdir(parents=True, exist_ok=True)
    signature = fingerprint(dict(model=model_hash, files=[{k: sha256(r[k]) for k in
        ('image_path', 'gt_mask_path', 'fov_path')} for r in rows],
        canvas=state['config']['data']['image_size'], threshold=.5,
        protocol='FP32; original-size probability restoration; FOV; same as training validation'))
    cache = folder/'records.json'
    if cache.exists():
        old = read(cache)
        if old['signature'] == signature and all(Path(r['mask']).is_file() and Path(r['errors']).is_file()
                                                 for r in old['records'].values()):
            spec['predictions'] = old['records']
            by_model[model_hash] = old['records']
            return
    print(f'导出分割：{spec["key"]}，检查点第{state["step"]}步', flush=True)
    model = freeze(load_model(state, 'student', SegmentationCore(state['config']).to(device)))
    records = {}
    for row in rows:
        batch = load_sample(row, state['config']['data']['image_size'], device, target='gt_mask_path')
        probability = restore_probability(model.forward_probability(batch['image']), batch['info'])
        with Image.open(row['gt_mask_path']) as raw:
            target = np.asarray(raw.convert('L')) > 0
        with Image.open(row['fov_path']) as raw:
            valid = np.asarray(raw.convert('L')) > 0
        metrics = segmentation_metrics(probability, target, valid, .5)
        pred = probability >= .5
        sid = row['sample_id']
        mask_path, error_path = folder/(sid+'.png'), folder/(sid+'.误差.png')
        save_png(mask_path, (pred & valid).astype(np.uint8)*255)
        errors = np.zeros((*valid.shape, 3), dtype=np.uint8)
        errors[pred & target & valid] = [82, 205, 148]
        errors[~pred & target & valid] = [255, 90, 90]
        errors[pred & ~target & valid] = [80, 155, 255]
        Image.fromarray(errors).save(error_path)
        records[sid] = dict(sample_id=sid, dataset=dataset(row), mask=str(mask_path.resolve()),
            errors=str(error_path.resolve()), dice=metrics['dice'], cldice=metrics['cldice'],
            recall=metrics['recall'], precision=metrics['precision'])
    del model, state
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    atomic_json(cache, dict(signature=signature, records=records))
    by_model[model_hash] = records
    spec['predictions'] = records


def mean(spec, name=None):
    records = list(spec['predictions'].values())
    if name:
        records = [r for r in records if r['dataset'] == name]
    return float(np.mean([r['dice'] for r in records]))


def panel(image, pic, left, top, width, height, nearest=False):
    tile = Image.new('RGB', (width, height), 'black')
    pic = ImageOps.contain(pic.convert('RGB'), (width, height),
                          Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS)
    tile.paste(pic, ((width-pic.width)//2, (height-pic.height)//2))
    image.paste(tile, (left, top))


def render(rows, specs, baseline, output, filename, title, subtitle, *, errors=False):
    margin, gap, width, tile = 18, 8, 350, 340
    count = len(specs)+2
    header, column_header, row_height, footer = 188, 174, 430, 118
    total_width = 2*margin+count*width+(count-1)*gap
    body_top = header+column_header+gap
    image = Image.new('RGB', (total_width, body_top+len(rows)*row_height+footer), BG)
    draw = ImageDraw.Draw(image)
    text(draw, title, margin, 12, total_width-2*margin, 33, bold=True)
    text(draw, subtitle, margin, 62, total_width-2*margin, 22, MUTED)
    text(draw, 'A＝真实图人工标注监督；C＝2-B合成图＋伪标签监督；U＝真实未标注图的EMA教师一致性',
         margin, 98, total_width-2*margin, 22, ACCENT)
    text(draw, '共同起点：8K预热最佳第500步；追加步数从0计。固定256画布、学习率1e-4，桥/GPG关闭。',
         margin, 132, total_width-2*margin, 21, MUTED)
    columns = [['原图', '真实灰度眼底图', '与右侧各组为同一病例', '完整验证集：8张真实图', 'DRIVE / STARE各4张'],
               ['人工标注 GT', '人工描绘的血管真值', '用于右侧Dice、clDice计算', '指标：原尺寸FOV内计算', '阈值0.5，逐图等权平均']]
    for spec in specs:
        group = spec['group']
        weights = {'baseline':'A预热；本轮追加0步', 'S0':'A=1；C=0；U=0',
                   'S1':'A=1；C=0.5；U=0', 'S2':'A=1；C=0.5；U最高0.1'}[group]
        selection = f'选用第{spec["step"]}步'
        if spec['step'] == 0:
            selection += '（保留预热权重）'
        columns.append([METHODS[group], weights, selection, f'8图均值 Dice {mean(spec):.4%}',
                        f'DRIVE {mean(spec,"DRIVE"):.2%} / STARE {mean(spec,"STARE"):.2%}'])
    for col, lines in enumerate(columns):
        left = margin+col*(width+gap)
        group = specs[col-2]['group'] if col >= 2 else None
        color = '#23433c' if group == 'S1' else ('#493c2c' if group == 'S2' else '#243b4d')
        draw.rectangle((left, header, left+width-1, header+column_header-1), fill=color)
        for number, value in enumerate(lines):
            text(draw, value, left+10, header+10+number*31, width-20,
                 23 if number == 0 else 20, ACCENT if number == 3 else TEXT, number == 0)
    for index, row in enumerate(rows):
        sid = row['sample_id']
        top = body_top+index*row_height
        with Image.open(row['image_path']) as raw:
            original = ImageOps.exif_transpose(raw).convert('L')
        with Image.open(row['gt_mask_path']) as raw:
            target = np.asarray(raw.convert('L'))
        with Image.open(row['fov_path']) as raw:
            valid = np.asarray(raw.convert('L')) > 0
        gt = Image.fromarray(np.where(valid, target, 0).astype(np.uint8))
        for col in range(count):
            left = margin+col*(width+gap)
            draw.rectangle((left, top, left+width-1, top+row_height-gap-1), fill='#1c2833')
            if col < 2:
                text(draw, sid, left+8, top+5, width-16, 23)
                text(draw, dataset(row)+'真实验证图' if col == 0 else '人工血管标注',
                     left+8, top+40, width-16, 21, MUTED)
                pic = original if col == 0 else gt
            else:
                record = specs[col-2]['predictions'][sid]
                delta = 100*(record['dice']-baseline['predictions'][sid]['dice'])
                text(draw, f'本图 Dice {record["dice"]:.4%}', left+8, top+5, width-16, 23)
                text(draw, f'clDice {record["cldice"]:.2%} · 较预热 {delta:+.2f}pp',
                     left+8, top+40, width-16, 19, ACCENT if delta > 0 else MUTED)
                with Image.open(record['errors'] if errors else record['mask']) as raw:
                    pic = raw.copy()
            panel(image, pic, left+5, top+76, tile, tile, nearest=col > 0)
    y = image.height-footer+8
    if errors:
        text(draw, '误差配色：绿色＝正确检出；红色＝漏检血管；蓝色＝误检。所有图仅显示有效视野。',
             margin, y, total_width-2*margin, 23)
    else:
        text(draw, '白色＝血管；黑色＝背景。表头均值对应全部8张验证图；每格指标对应本行病例。',
             margin, y, total_width-2*margin, 23)
    text(draw, 'S0、S2最佳候选均为第0步，因此最佳候选图中与预热相同；统一2000步图展示实际续训后的差异。',
         margin, y+34, total_width-2*margin, 21, ACCENT)
    text(draw, 'U从0逐步增至0.1（前1500步）；全部病例按验证集顺序展示。本图为真实图分割，未新增测试集评价。',
         margin, y+67, total_width-2*margin, 20, MUTED)
    path = output/filename
    image.save(path, format='JPEG', quality=96, subsampling=0)
    print('已生成：'+str(path), flush=True)
    return filename


def main(args):
    run, output = args.run_dir.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    launch, result = read(run/'launch.json'), read(run/'result.json')
    cfg = launch['config']
    rows = [json.loads(line) for line in Path(cfg['paths']['input_manifest']).read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r['split'] == 'val' and r.get('gt_mask_path')]
    assert len(rows) == 8 and all(sum(dataset(r) == d for r in rows) == 4 for d in ('DRIVE', 'STARE'))
    expected = {r['group']: r for r in result['groups']}
    specs = [dict(key='baseline', group='baseline', step=0,
                  checkpoint=str(Path(launch['source'])/'checkpoints/warmup_best.pt'))]
    for kind in ('best', 'last'):
        for group in ('S0', 'S1', 'S2'):
            specs.append(dict(key=f'{group}_{kind}', group=group,
                              step=expected[group]['best_step'] if kind == 'best' else 2000,
                              checkpoint=str(run/group/f'student_{kind}.pt')))
    torch.set_num_threads(2)
    device = torch.device(args.device)
    by_model = {}
    for spec in specs:
        predict(spec, rows, output, device, by_model)
        if spec['group'] != 'baseline':
            log = [json.loads(line) for line in (run/spec['group']/'validation.jsonl').read_text().splitlines()]
            reference = next(r for r in log if r['step'] == spec['step'])
            reference_by_id = {r['sample_id']: r for r in reference['records']}
            error = max(abs(r['dice']-reference_by_id[sid]['dice']) for sid, r in spec['predictions'].items())
            if error > 1e-6:
                raise ValueError(f'{spec["key"]}重算Dice与训练记录不一致：最大差值{error}')
    baseline = specs[0]
    generated = []
    for kind, models, label in [('最佳候选', specs[1:4], '按验证集选择最佳权重（允许第0步保底）'),
                                ('统一2000步', [baseline]+specs[4:7], '相同2000次更新：保留预热基线，直接比较续训后的分割')]:
        for error_maps in ([False] if kind == '最佳候选' else [False, True]):
            prefix = kind+('_误差着色' if error_maps else '')
            title = 'S0 / S1 / S2 真实图分割对照｜'+kind+('｜误差着色' if error_maps else '')
            generated.append(render(rows, models, baseline, output, prefix+'_全部8图.jpg', title,
                                    label, errors=error_maps))
            for page, name in enumerate(('DRIVE', 'STARE'), 1):
                subset = [row for row in rows if dataset(row) == name]
                generated.append(render(subset, models, baseline, output, prefix+f'_第{page}页_{name}.jpg',
                                        title, f'{label} · 第{page}页：{name}全部4张验证图', errors=error_maps))
    records = []
    for spec in specs:
        for sid, record in spec['predictions'].items():
            records.append(dict(method=spec['key'], description=METHODS[spec['group']],
                step=spec['step'], sample_id=sid, dataset=record['dataset'], dice=record['dice'], cldice=record['cldice'],
                checkpoint=spec['checkpoint'], checkpoint_sha256=spec['checkpoint_sha256'],
                model_fingerprint=spec['model_fingerprint'], mask=record['mask'], errors=record['errors']))
    with (output/'逐图指标与权重.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    atomic_json(output/'图像来源与核查.json', dict(run_dir=str(run), split='val', threshold=.5,
        images=generated, records=records, metric_match_tolerance=1e-6,
        evaluation='原尺寸FOV；逐病例Dice重算与对应训练验证记录一致；仅8张已用验证图',
        duplicate_best_weights='S0_best and S2_best are identical to baseline by student fingerprint'))
    lines = ['# S0/S1/S2 逐病例方法对照图', '',
             '仿照历史2b同条件图排版。每行固定同一真实验证病例，表头标明方法、损失权重、所用追加步数与8图平均Dice；每格标明本图Dice、clDice及相对预热的变化。', '',
             'A＝真实图人工标注监督；C＝2-B合成图与伪标签监督；U＝真实未标注图EMA教师一致性。GT为真实人工标注。', '',
             '最佳候选图中S0、S2均选第0步，输出与预热完全相同；统一2000步图额外列出预热，展示实际更新后的方法差异。误差图绿色为正确检出、红色为漏检、蓝色为误检。', '',
             '表头均值取全部8张验证图；分页没有重新选择病例或权重。Dice在原尺寸FOV内计算，推理画布仍为256。重算的逐病例Dice已与训练记录核对，本次没有新增测试集评价。', '']
    lines += [f'- [{name}]({name})' for name in generated]
    lines += ['', '[逐图指标与实际权重](逐图指标与权重.csv) · [图像来源与核查](图像来源与核查.json)', '',
              '重新生成：`python -B scripts/render_student_ablation.py --device cuda:0`。不进行任何训练。', '']
    (output/'README.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, default=PROJECT/'runs/geobridge_ts/student_ablation_8k_20261215')
    p.add_argument('--output', type=Path,
                   default=PROJECT/'实验结果汇总/2026-12-15_8k_学生S0S1S2消融/逐病例方法对照图')
    p.add_argument('--device', default='cpu')
    main(p.parse_args())
