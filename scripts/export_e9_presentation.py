"""Create a presentation-style E9 Dice table matching the project summary sheets."""
from pathlib import Path
import argparse
import json

import xlsxwriter


TARGETS = (
    ('fives', 'FIVES · 200 张', 'FIVES · 20 张'),
    ('drive', 'DRIVE · 20 张', '无人工验证'),
    ('stare', 'STARE-AH · 20 张', '无人工验证'),
)
CHECKPOINTS = (23103, 2760)


def load_results(path):
    rows = json.loads(path.read_text(encoding='utf-8'))
    indexed = {(r['name'], r['source']['step']): r for r in rows}
    expected = {(method, step) for method in ('E9-A', 'E9-B') for step in CHECKPOINTS}
    missing = expected - set(indexed)
    if missing:
        raise ValueError(f'缺少 E9 结果 {sorted(missing)}')
    return indexed


def make_workbook(output, indexed):
    book = xlsxwriter.Workbook(output, {'strings_to_urls': False, 'strings_to_formulas': False})
    header = book.add_format({
        'bg_color': '#176F75', 'font_color': 'white', 'bold': True, 'font_size': 12,
        'text_wrap': True, 'valign': 'vcenter', 'align': 'center',
        'border': 1, 'border_color': '#D6E4E8',
    })
    body_a = book.add_format({
        'bg_color': '#F0F6FA', 'font_size': 12, 'align': 'center', 'valign': 'vcenter',
        'border': 1, 'border_color': '#FFFFFF',
    })
    body_b = book.add_format({
        'bg_color': '#E2F1ED', 'font_size': 12, 'align': 'center', 'valign': 'vcenter',
        'border': 1, 'border_color': '#FFFFFF',
    })
    number_a = book.add_format({
        'bg_color': '#F0F6FA', 'font_size': 12, 'align': 'center', 'valign': 'vcenter',
        'num_format': '0.0000', 'border': 1, 'border_color': '#FFFFFF',
    })
    number_b = book.add_format({
        'bg_color': '#E2F1ED', 'font_size': 12, 'align': 'center', 'valign': 'vcenter',
        'num_format': '0.0000', 'border': 1, 'border_color': '#FFFFFF',
    })
    best = book.add_format({
        'bg_color': '#AFE2C8', 'font_color': '#075E43', 'bold': True, 'font_size': 12,
        'align': 'center', 'valign': 'vcenter', 'num_format': '0.0000',
        'border': 1, 'border_color': '#FFFFFF',
    })
    best_text = book.add_format({
        'bg_color': '#AFE2C8', 'font_color': '#075E43', 'bold': True, 'font_size': 11,
        'align': 'center', 'valign': 'vcenter', 'border': 1, 'border_color': '#FFFFFF',
        'text_wrap': True,
    })
    note = book.add_format({'font_size': 11, 'text_wrap': True, 'valign': 'top'})

    ws = book.add_worksheet('实验九汇报表')
    ws.freeze_panes(1, 3)
    ws.set_row(0, 54)
    headers = [
        '人工训练', '源域验证', '目标测试', 'Kaggle 原图伪标签',
        'E9-A · 画布拟合 Dice', 'E9-B · 画布拟合 Dice',
        'E9-A · Dice\n23103 步', 'E9-B · Dice\n23103 步',
        'E9-A · Dice\n2760 步', 'E9-B · Dice\n2760 步', '本行最佳',
    ]
    ws.write_row(0, 0, headers, header)
    widths = [17, 17, 19, 22, 19, 19, 17, 17, 17, 17, 19]
    for col, width in enumerate(widths):
        ws.set_column(col, col, width)

    for row_idx, (domain, target, source) in enumerate(TARGETS, 1):
        stripe = row_idx % 2 == 0
        text_fmt = body_b if stripe else body_a
        number_fmt = number_b if stripe else number_a
        a_end = indexed[('E9-A', 23103)]
        b_end = indexed[('E9-B', 23103)]
        a_three = indexed[('E9-A', 2760)]
        b_three = indexed[('E9-B', 2760)]
        values = [
            'FIVES · 0 张', source, target, 'Kaggle · 920 张',
            a_end['metrics']['kaggle']['canvas_dice'],
            b_end['metrics']['kaggle']['canvas_dice'],
            a_end['metrics'][domain]['dice'], b_end['metrics'][domain]['dice'],
            a_three['metrics'][domain]['dice'], b_three['metrics'][domain]['dice'],
        ]
        # The row winner compares target-test Dice at the four checkpoints.
        # Kaggle fitting scores are shown for reference and are excluded.
        numeric = values[6:10]
        best_index = 6 + max(range(len(numeric)), key=lambda i: numeric[i])
        best_labels = {
            4: 'E9-A · 23103步画布', 5: 'E9-B · 23103步画布',
            6: 'E9-A · 23103步', 7: 'E9-B · 23103步',
            8: 'E9-A · 2760步', 9: 'E9-B · 2760步',
        }
        for col, value in enumerate(values):
            if col >= 4:
                fmt = best if col == best_index else number_fmt
                ws.write_number(row_idx, col, value, fmt)
            else:
                ws.write(row_idx, col, value, text_fmt)
        ws.write(row_idx, 10, best_labels[best_index], best_text)
        if row_idx in (1, 2, 3):
            ws.set_row(row_idx, 32)

    ws.autofilter(0, 0, len(TARGETS), len(headers) - 1)
    ws.conditional_format(1, 4, len(TARGETS), 9, {
        'type': '3_color_scale', 'min_color': '#F0F6FA',
        'mid_color': '#D8F0E4', 'max_color': '#AFE2C8',
    })

    info = book.add_worksheet('说明')
    info.set_column(0, 0, 22)
    info.set_column(1, 1, 110)
    notes = [
        ('实验', 'E9 纯伪标签训练与评估。人工训练量为 0，使用 E6/E8 已有预训练权重。'),
        ('E9-A', '复用 E8 普通 RGB U-Net 预训练权重。'),
        ('E9-B', '复用 E6 StructureAuxUNet 预训练权重，评估时移除结构辅助头。'),
        ('23103 步', '固定末步结果，主结果使用原图坐标 Dice。'),
        ('2760 步', '历史三轮检查点结果，用于训练早期对照。'),
        ('伪标签拟合', '画布拟合 Dice 以 920 张 Kaggle part_01 伪标签为目标，属于训练拟合指标。'),
        ('目标测试', 'FIVES 200 张、DRIVE 20 张、STARE-AH 20 张，均为原图坐标 Dice。'),
        ('数据状态', 'part_02 至 part_08 的新 FR-UNet 分割结果未用于本实验训练。'),
        ('原始文件', '实验九结果汇总.xlsx、results.json、all_metrics.csv。'),
    ]
    info.write_row(0, 0, ['项目', '说明'], header)
    info.set_row(0, 32)
    for i, row in enumerate(notes, 1):
        info.write(i, 0, row[0], body_b if i % 2 == 0 else body_a)
        info.write(i, 1, row[1], note)
    book.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1] / 'runs/fives_e9_pseudo_only')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or root / '实验九汇报表.xlsx').resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    make_workbook(output, load_results(root / 'results.json'))
    print(output)


if __name__ == '__main__':
    main()
