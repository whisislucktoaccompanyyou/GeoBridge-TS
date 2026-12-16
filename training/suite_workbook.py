"""Excel report built only from saved experiment artifacts, without model inference."""
import csv
import json
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import xlsxwriter


# Display order pairs each main experiment with its ablation.
EXPERIMENTS = {
    'manual_baseline': ('B0', '纯人工 RGB U-Net', '无', '整图人工监督，作为统一基线'),
    'patch_rsf': ('M1', 'RSF-Conv U-Net', '无', '原图裁块，旋转与尺度傅里叶卷积，重叠滑窗'),
    'patch_unet': ('A1', '普通 U-Net 裁块', '无', '保持裁块和滑窗设置，采用普通卷积'),
    'wnet_gamma': ('M2', 'W-Net ＋ 通道 Gamma', '无', '两级监督，三个通道独立采样 Gamma'),
    'wnet_no_gamma': ('A2', 'W-Net 无 Gamma', '无', '相同两级网络和权重设置，关闭 Gamma'),
    'pseudo_pretrain': ('M3', '伪标签预训练', 'X＋P 预训练', '全网络预训练，再仅用源域人工标注微调'),
    'ssl_pretrain': ('M4', '原图自监督预训练', 'X 去噪重建', '去噪重建后移植编码器，仅用人工标注训练分割'),
    'dual_head': ('M5', '共享编码器双头', 'X＋P 伪标签头', '两个头分别监督，只测试人工头'),
    'dual_head_single': ('A5', '共享编码器单头', 'X＋P 共用头', '两条训练数据流共用一个输出头'),
    'style_kaggle': ('M6', '原图风格增强', 'X 风格统计', '将颜色统计应用于人工训练图，掩膜保持不变'),
    'style_off': ('A6', '关闭风格增强', '无', '保留人工训练流程，关闭风格变换'),
    'structure_aux': ('M7', '血管结构辅助', 'X＋P 结构头', '骨架与距离图辅助监督，风险区域降权或忽略'),
    'structure_off': ('A7', '关闭结构辅助', '无', '只训练人工分割主任务'),
}
DOMAINS = {'drive': 'DRIVE', 'stare': 'STARE-AH'}
METRIC_NAMES = dict(dice='Dice', iou='IoU', cldice='clDice', precision='Precision',
                    recall='Recall', specificity='Specificity', accuracy='Accuracy',
                    roc_auc='ROC-AUC', pr_auc='PR-AUC', mcc='MCC')
NAVY, TEAL, INK = '#193B51', '#196D75', '#183B54'
PERCENT, MCC, DELTA = '0.00%', '0.0000', '+0.00;-0.00;0.00'


def read_tasks(root, rows):
    """Check split membership before labelling an Excel row as completed."""
    root = Path(root)
    tasks = []
    if not rows:
        raise ValueError(f'{root} 缺少已完成测试的 summary.json')
    if len({r['mock'] for r in rows}) != 1:
        raise ValueError('正式结果和模拟结果不能合并到同一张表')
    for row in rows:
        method, direction, seed = row['method'], row['direction'], row['seed']
        folder = root / method / direction / f'seed_{seed}'
        cfg = json.loads((folder/'config.json').read_text(encoding='utf-8'))
        if any(cfg[k] != row[k] for k in ('method', 'direction', 'seed', 'mock', 'threshold')):
            raise ValueError(f'{folder} 配置与结果不一致')
        manifest = [json.loads(line) for line in
                    (folder/'cross_domain_manifest.jsonl').read_text(encoding='utf-8').splitlines()
                    if line.strip()]
        source, target = direction.split('_to_')
        counts = Counter((s['domain'], s['split']) for s in manifest)
        if counts != {(source, 'train'): 16, (source, 'val'): 4, (target, 'test'): 20}:
            raise ValueError(f'{folder} 训练、验证、测试数量不符')
        with (folder/'test/metrics.csv').open(encoding='utf-8-sig', newline='') as stream:
            per_image = list(csv.DictReader(stream))
        ids = {s['sample_id'] for s in manifest if s['split'] == 'test'}
        if (len(ids) != 20 or len(per_image) != 20 or row['n'] != 20
                or {s['sample_id'] for s in per_image} != ids):
            raise ValueError(f'{folder} 逐图记录与测试清单不一致')
        tasks.append(dict(row, kaggle_samples=cfg['kaggle_samples'], per_image=per_image,
                          imported=cfg['weights']['status'] == 'loaded'))
    order = list(EXPERIMENTS)
    return sorted(tasks, key=lambda r: (r['seed'], order.index(r['method']), r['direction']))


def planned_tasks(seed=2026):
    from training.method_suite import METHODS, DIRECTIONS
    return [dict(method=method, direction=direction, seed=seed, control=METHODS[method].control)
            for method in EXPERIMENTS for direction in DIRECTIONS]


class Report:
    def __init__(self, book):
        self.book = book
        self.cell = lru_cache(maxsize=None)(self._format)

    def _format(self, fill, fmt=None, bold=False, left=False, color=INK, size=11):
        params = dict(font_name='Microsoft YaHei', font_size=size, font_color=color,
                      bg_color=fill, bold=bold, align='left' if left else 'center',
                      valign='vcenter', indent=int(left))
        if fmt:
            params['num_format'] = fmt
        return self.book.add_format(params)

    def table(self, name, title, note, headers, widths, body, *, freeze=4, accent=TEAL,
              left=(0,), formats=None, strong=(), pairs=False, height=25):
        sheet = self.book.add_worksheet(name)
        sheet.hide_gridlines(2)
        sheet.set_zoom(85)
        sheet.set_tab_color(accent)
        sheet.freeze_panes(3, freeze)
        sheet.set_landscape()
        sheet.set_paper(8)  # A3
        sheet.fit_to_pages(1, 0)
        sheet.repeat_rows(0, 2)
        sheet.set_margins(.25, .25, .35, .35)
        sheet.set_footer('&LGeoBridge-TS    /    &A&R&P / &N')
        for i, width in enumerate(widths):
            sheet.set_column(i, i, width)
        for i, text in enumerate([title, note]):
            sheet.set_row(i, 32 if not i else 27)
            sheet.merge_range(i, 0, i, len(headers)-1, text,
                              self.cell(NAVY, bold=True, left=True, color='white', size=15 if not i else 11))
        sheet.set_row(2, 31)
        sheet.write_row(2, 0, headers, self.cell(accent, bold=True, color='white'))
        sheet.autofilter(2, 0, len(body)+2, len(headers)-1)
        palette = ['#F0F5FB', '#E6F5F0'] if pairs else ['#FAFCFE', '#ECF3F9']
        for i, values in enumerate(body, 3):
            if not len(values) == len(headers) == len(widths):
                raise ValueError(f'{name} 第 {i+1} 行列数错误')
            sheet.set_row(i, height)
            for j, value in enumerate(values):
                fill = palette[(i-3) % 2]
                color = INK
                if value in ('待运行', '待核验', '未达标'):
                    fill, color = '#FFF3DD', '#905113'
                elif value == '达标':
                    fill, color = '#C6EEDD', '#065D4C'
                elif value == '模拟':
                    fill, color = '#FBE7D5', '#934B16'
                elif value == '—':
                    color = '#8094A5'
                sheet.write(i, j, value, self.cell(fill, (formats or {}).get(j),
                                                 j in strong, j in left, color))
        return sheet

    def summary(self, tasks):
        mock = tasks[0].get('mock', False)
        pending = 'per_image' not in tasks[0]
        name = '模拟结果' if mock else '正式结果'
        title = f"七种分割方法    /    {name}    ·    {len(tasks)} 个方向任务"
        if pending:
            note = '计划划分    /    正式训练尚未运行，实测指标留空。Kaggle 样本量以质检与去重后的清单为准。'
        elif mock:
            note = '仅作流程验证    /    全部图像与标签均为模拟数据。数值不可用于判断泛化性能或筛选方法。'
        else:
            note = '目标域最终测试    /    按源域验证 Dice 选择学生，阈值 0.5。差值单位为百分点，未定义或缺少匹配项显示为横线。'
        headers = ['实验名称', '人工训练', '源域验证', '目标测试', 'Kaggle 用途', '可用池数量', '状态',
                   *METRIC_NAMES.values(), 'Dice > 70%', '匹配人工', 'Δ 匹配人工', '消融对照', 'Δ 对照',
                   'Δ 统一基线', '验证 Dice', '学生步数', '训练种子', '有效图数不足的指标', '方法 ID']
        widths = [33, 19, 19, 19, 20, 15, 13, 15, 13, 13, 16, 14, 17, 15, 15, 15, 13,
                  17, 15, 17, 15, 15, 17, 16, 15, 15, 48, 25]
        body = []
        for task in tasks:
            method = task['method']
            code, label, pool, _ = EXPERIMENTS[method]
            source, target = (DOMAINS[key] for key in task['direction'].split('_to_'))
            if method == 'pseudo_pretrain' and task.get('imported'):
                pool = '导入 X＋P 权重'
            size = '—' if pool == '无' else task.get('kaggle_samples', '待核验')
            status = '待运行' if pending else ('模拟' if mock else '已完成')
            line = [f'{code}｜{label}', f'{source} · 16 张', f'{source} · 4 张',
                    f'{target} · 20 张', pool, size, status]
            if pending:
                control = EXPERIMENTS[task['control']][0]
                line.extend([None]*11 + ['B0' if control == 'A5' else control, None, control]
                            + [None]*4 + [task['seed'], None, method])
            else:
                line.extend(task[m] if task[m] is not None else '—' for m in METRIC_NAMES)
                def change(key):
                    return task[key]*100 if task[key] is not None else '—'
                short = '、'.join(f"{name} {task['n_'+m]}/20" for m, name in METRIC_NAMES.items()
                                 if task['n_'+m] < 20)
                line.extend(['—' if task['dice'] is None else ('达标' if task['dice'] > .70 else '未达标'),
                             EXPERIMENTS[task['matched_manual']][0], change('delta_matched_manual'),
                             EXPERIMENTS[task['control']][0], change('delta_control'),
                             change('delta_manual'), task['source_val_dice'], task['student_step'],
                             task['seed'], short or '—', method])
            body.append(line)
        formats = {i: PERCENT for i in range(7, 16)}
        formats.update({5: '#,##0', 16: MCC, 19: DELTA, 21: DELTA, 22: DELTA, 23: PERCENT, 24: '#,##0'})
        sheet = self.table(name, title, note, headers, widths, body, formats=formats,
                           left=(0, 26, 27), strong=(7,), pairs=True, accent='#946034' if mock else TEAL)
        sheet.write_comment('F3', '该任务实际可用的 Kaggle 原图张数或 X/P 对数。不同于训练步数或实际抽取的唯一样本数。')
        sheet.write_comment('L3', 'Recall 与 Sensitivity 含义相同。')
        sheet.write_comment('Q3', 'MCC 为相关系数，取值范围为 −1 至 1。')
        sheet.write_comment('T3', '当前测试 Dice 减去同方向、同种子的匹配人工基线 Dice，乘以 100。')

    def images(self, tasks):
        mock = tasks[0]['mock']
        name = '模拟逐图' if mock else '正式逐图'
        body = []
        for task in tasks:
            source, target = (DOMAINS[key] for key in task['direction'].split('_to_'))
            code, label, *_ = EXPERIMENTS[task['method']]
            for image in task['per_image']:
                body.append([f'{code}｜{label}', source, target, image['sample_id'], task['seed'],
                             *(float(image[m]) if image[m] else '—' for m in METRIC_NAMES),
                             *(int(image[k]) for k in ('tp', 'fp', 'fn', 'tn'))])
        self.table(name, f'{name}    /    {len(body):,} 条测试记录',
                   '按原图有效视野计算。阈值 0.5，横线表示指标无定义。每个方法、方向、种子下各有 20 个独立测试 ID。',
                   ['实验名称', '源域', '测试集', '样本 ID', '种子', *METRIC_NAMES.values(), 'TP', 'FP', 'FN', 'TN'],
                   [33, 15, 15, 24, 12, 14, 13, 13, 16, 13, 17, 15, 15, 15, 13, 13, 13, 13, 13],
                   body, formats={**dict.fromkeys(range(5, 14), PERCENT), 14: MCC,
                                  **dict.fromkeys(range(15, 19), '#,##0')},
                   strong=(5,), height=21, accent='#946034' if mock else TEAL)

    def methods(self):
        body = [[code, label, method, pool, description]
                for method, (code, label, pool, description) in EXPERIMENTS.items()]
        self.table('方法索引', '实验设计    /    1 个基线、7 个方法、5 个消融',
                   'B 为纯人工基线，M 为主方法，A 为同编号消融。X 是 Kaggle 原图，P 是离线伪标签。M3 和 M4 对照 B0。',
                   ['编号', '实验名称', '--methods 参数', 'Kaggle 用途', '关键设置'],
                   [10, 29, 26, 23, 64], body, freeze=2, left=(1, 2, 3, 4), strong=(0,), height=29)


def export_results(root, rows, output=None):
    tasks = read_tasks(root, rows)
    output = Path(output) if output else Path(root)/'method_suite_results.xlsx'
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix('.tmp.xlsx')
    with xlsxwriter.Workbook(tmp, {'strings_to_formulas': False, 'strings_to_urls': False}) as book:
        report = Report(book)
        report.summary(tasks)
        report.methods()
        report.images(tasks)
    os.replace(tmp, output)
    return output
