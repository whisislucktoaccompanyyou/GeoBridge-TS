#!/usr/bin/env python3
"""Append completed E11/E13 results to the existing E10/E12/E14 workbook."""
from __future__ import annotations
import argparse, copy, json
from pathlib import Path
import openpyxl
from openpyxl.comments import Comment
from openpyxl.styles import PatternFill, Font


DOMAINS = [('fives', 'FIVES · 200 张'), ('drive', 'DRIVE · 20 张'), ('stare', 'STARE-AH · 20 张')]
NEW = [
    ('E11-A_64', '实验十一-A · Dice\n768 分辨率'),
    ('E11-B_64', '实验十一-B · Dice\n1024 分辨率'),
    ('E13_A_64', '实验十三-A · Dice\n置信度加权'),
    ('E13_B_64', '实验十三-B · Dice\n软概率标签'),
    ('E15-A', '实验十五-A\nFR-UNet 随机初始化'),
    ('E15-B', '实验十五-B\nFR-UNet 直接微调'),
    ('E15-C', '实验十五-C\nFR-UNet 伪标签再微调'),
]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run_dir', type=Path)
    p.add_argument('--workbook', type=Path)
    args = p.parse_args()
    root = args.run_dir.resolve()
    book_path = (args.workbook or root/'E10_E14结果汇总.xlsx').resolve()
    wb = openpyxl.load_workbook(book_path)
    ws = wb['Dice对比']

    results = {}
    for job, _ in NEW[:4]:
        if job.startswith('E11-A'):
            source_root = root.parent/'fives_e11_A_20261222_all_new'
        elif job.startswith('E11-B'):
            source_root = root.parent/'fives_e11_B_20261222_all_new'
        else:
            source_root = root.parent/'fives_e13_20261223_all_new'
        result = read(source_root/('jobs/evaluate_'+job+'/evaluation_result.json'))
        results[job] = result['metrics']
    validation = {mode: read(root/f'../fives_e15_{mode}_20261222/result.json') if False else None for mode in 'ABC'}
    for mode in 'ABC':
        path = root.parent/f'fives_e15_{mode}_20261222/result.json'
        validation[mode] = read(path)

    old_last = ws.max_column
    header_style = copy.copy(ws.cell(1, old_last). _style)
    header_font = copy.copy(ws.cell(1, old_last).font)
    header_fill = copy.copy(ws.cell(1, old_last).fill)
    header_alignment = copy.copy(ws.cell(1, old_last).alignment)
    for offset, (_, title) in enumerate(NEW, 1):
        cell = ws.cell(1, old_last + offset, title)
        cell._style = copy.copy(ws.cell(1, old_last)._style)
        cell.font = copy.copy(header_font); cell.fill = copy.copy(header_fill); cell.alignment = copy.copy(header_alignment)
        ws.column_dimensions[cell.column_letter].width = 20
    domain_rows = {'FIVES · 200 张': 2, 'DRIVE · 20 张': 3, 'STARE-AH · 20 张': 4}
    for domain, label in DOMAINS:
        r = domain_rows[label]
        vals = [results[j][domain]['dice'] for j, _ in NEW[:4]] + ['—', '—', '—']
        for offset, value in enumerate(vals, 1):
            cell = ws.cell(r, old_last + offset, value)
            cell._style = copy.copy(ws.cell(r, old_last)._style)
            cell.alignment = copy.copy(ws.cell(r, old_last).alignment)
            cell.font = copy.copy(ws.cell(r, old_last).font)
            if isinstance(value, float): cell.number_format = '0.0000'
            else:
                cell.comment = Comment('E15 当前脚本保存的是 FIVES 验证集 Dice，尚未生成三个测试域的统一推理评估。', '实验记录')
    # Recompute green best cells across all available target Dice values.
    for r in range(2, 5):
        numeric = [ws.cell(r, c) for c in range(6, old_last + 5)]
        numeric = [c for c in numeric if isinstance(c.value, (float, int))]
        if numeric:
            best = max(numeric, key=lambda c: c.value)
            for c in numeric:
                c.fill = PatternFill('solid', fgColor='B7E8D1' if c.coordinate == best.coordinate else ('E7F3F0' if r % 2 else 'F4F8FC'))
                c.font = Font(name='微软雅黑', size=11, bold=c.coordinate == best.coordinate, color='00543F' if c.coordinate == best.coordinate else '17354A')

    if 'E15验证结果' in wb.sheetnames: del wb['E15验证结果']
    vws = wb.create_sheet('E15验证结果')
    vws.sheet_view.showGridLines = False
    vws.append(['实验', '初始化', '训练步数', 'FIVES验证 Dice', '训练耗时（秒）', '说明'])
    for cell in vws[1]:
        cell.fill = PatternFill('solid', fgColor='176F75'); cell.font = Font(name='微软雅黑', size=11, bold=True, color='FFFFFF')
    desc = {'A': '随机初始化后伪标签预训练，再人工微调', 'B': '已有 FR-UNet 权重直接人工微调', 'C': '已有 FR-UNet 权重先伪标签训练，再人工微调'}
    for mode in 'ABC':
        d = validation[mode]
        vws.append([f'E15-{mode}', desc[mode], d['step'], d['best_validation_dice'], d['seconds'], '验证集结果，未等同于三域测试 Dice'])
        for cell in vws[vws.max_row]:
            cell.fill = PatternFill('solid', fgColor='E7F3F0' if vws.max_row % 2 else 'F4F8FC'); cell.alignment = copy.copy(vws['A1'].alignment)
        vws.cell(vws.max_row, 4).number_format = '0.0000'
    for col, width in zip('ABCDEF', [14, 34, 14, 18, 18, 42]): vws.column_dimensions[col].width = width
    vws.freeze_panes = 'A2'; vws.auto_filter.ref = vws.dimensions
    wb.save(book_path)
    md = book_path.with_suffix('.md')
    with md.open('a', encoding='utf-8') as stream:
        stream.write('\n\n## E11、E13、E15 补充结果\n\n')
        stream.write('| 测试域 | E11-A | E11-B | E13-A | E13-B | E15 |\n|---|---:|---:|---:|---:|---|\n')
        for domain, label in DOMAINS:
            stream.write(f'| {label} | ' + ' | '.join(f'{results[j][domain]["dice"]:.4f}' for j, _ in NEW[:4]) + ' | 见 E15验证结果 工作表 |\n')
    print(book_path)


if __name__ == '__main__': main()
