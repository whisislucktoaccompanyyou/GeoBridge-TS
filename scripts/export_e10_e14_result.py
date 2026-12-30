#!/usr/bin/env python3
"""Export completed E10/E12/E14 results in the requested Excel layout."""
from __future__ import annotations
import json
from pathlib import Path
import argparse
import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

METHODS = [
    ('E10_64', '实验十 · Dice\n伪标签预训练后微调'),
    ('E12_A_64', '实验十二-A · Dice\n可微中心线约束'),
    ('E12_B_64', '实验十二-B · Dice\n保留结构头'),
    ('E12_C_64', '实验十二-C · Dice\n错误区域加权'),
    ('E14_A_64', '实验十四-A · Dice\n逐步解冻'),
    ('E14_B_64', '实验十四-B · Dice\n固定 BN 统计'),
    ('E14_C_64', '实验十四-C · Dice\n混合微调'),
]
DOMAINS = [('fives', 'FIVES · 200 张'), ('drive', 'DRIVE · 20 张'), ('stare', 'STARE-AH · 20 张')]
TEAL = '176F75'
LIGHT = 'E7F3F0'
GREEN = 'B7E8D1'
WHITE = 'FFFFFF'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    output = (args.output or root/'E10_E14结果汇总.xlsx').resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    summaries = {}
    training = {}
    for job, _ in METHODS:
        result = read(root/'jobs'/f'evaluate_{job}'/'evaluation_result.json')
        summaries[job] = result['metrics']
        training[job] = read(root/'jobs'/job/'training_result.json')

    wb = Workbook()
    ws = wb.active
    ws.title = 'Dice对比'
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = 'D2'
    headers = ['人工训练', '源域验证', '目标测试', 'Kaggle 原图\n实验十至十四', '大模型伪标签\n实验十至十四'] + [title for _, title in METHODS]
    ws.append(headers)
    widths = [17, 17, 20, 18, 20] + [20] * len(METHODS)
    for i, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = width
    for cell in ws[1]:
        cell.fill = PatternFill('solid', fgColor=TEAL)
        cell.font = Font(name='微软雅黑', size=11, bold=True, color=WHITE)
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    ws.row_dimensions[1].height = 58
    for domain, domain_name in DOMAINS:
        values = [summaries[j][domain]['dice'] for j, _ in METHODS]
        best = max(range(len(values)), key=lambda i: values[i])
        row = ['FIVES · 64 张', 'FIVES · 20 张', domain_name, '各 7,701 张', '各 7,701 张'] + values
        ws.append(row)
        r = ws.max_row
        for c, cell in enumerate(ws[r], 1):
            cell.fill = PatternFill('solid', fgColor=LIGHT if r % 2 else 'F4F8FC')
            cell.font = Font(name='微软雅黑', size=11, color='17354A')
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
            if c >= 6:
                cell.number_format = '0.0000'
        best_cell = ws.cell(r, 6 + best)
        best_cell.fill = PatternFill('solid', fgColor=GREEN)
        best_cell.font = Font(name='微软雅黑', size=11, bold=True, color='00543F')
        ws.row_dimensions[r].height = 28
    for r in range(2, 5):
        ws.cell(r, 1).border = Border(top=Side(style='medium', color='73ADA8'))
    ws.auto_filter.ref = ws.dimensions
    ws.print_area = ws.dimensions
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = 'landscape'
    ws.page_setup.fitToWidth = 1

    detail = wb.create_sheet('全部指标')
    detail.sheet_view.showGridLines = False
    columns = ['实验', '测试域', 'Dice', 'IoU', 'clDice', 'Precision', 'Recall', 'Specificity', 'Accuracy', 'ROC-AUC', 'PR-AUC', 'MCC', '验证 Dice', '选中步数']
    detail.append(columns)
    for cell in detail[1]:
        cell.fill = PatternFill('solid', fgColor=TEAL)
        cell.font = Font(name='微软雅黑', size=10, bold=True, color=WHITE)
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    for job, title in METHODS:
        for domain, domain_name in DOMAINS:
            m = summaries[job][domain]
            detail.append([title.replace('\n', ' '), domain_name, m['dice'], m['iou'], m['cldice'], m['precision'], m['recall'], m['specificity'], m['accuracy'], m['roc_auc'], m['pr_auc'], m['mcc'], training[job]['selected_val_dice'], training[job]['selected_step']])
            r = detail.max_row
            for c, cell in enumerate(detail[r], 1):
                cell.fill = PatternFill('solid', fgColor=LIGHT if r % 2 else 'F4F8FC')
                cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
                if 3 <= c <= 13:
                    cell.number_format = '0.0000'
    for c in range(1, len(columns) + 1):
        detail.column_dimensions[get_column_letter(c)].width = 18 if c < 3 else 14
    detail.freeze_panes = 'C2'
    detail.auto_filter.ref = detail.dimensions
    wb.save(output)
    md = output.with_suffix('.md')
    lines = ['# E10、E12、E14 已完成实验结果', '', f'结果目录：`{root}`', '', '| 测试域 | ' + ' | '.join(t.replace('\n', ' ') for _, t in METHODS) + ' |', '|---|' + '|'.join(['---'] * len(METHODS)) + '|']
    for domain, domain_name in DOMAINS:
        lines.append('| ' + domain_name + ' | ' + ' | '.join(f'{summaries[j][domain]["dice"]:.4f}' for j, _ in METHODS) + ' |')
    md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
