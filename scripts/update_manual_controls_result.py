#!/usr/bin/env python3
"""Append the completed manual-control results to the E10/E11/E14 tables."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import openpyxl
from openpyxl.comments import Comment
from openpyxl.styles import Font, PatternFill


COUNTS = (0, 4, 8, 16, 32, 64, 580)
DOMAINS = (("fives", "FIVES · 200 张"), ("drive", "DRIVE · 20 张"), ("stare", "STARE-AH · 20 张"))
NEW = (
    ("E14B_manual_ft", "实验十四-B · Dice\n同 E10 初始化仅人工微调"),
    ("manual_full", "完整人工基线\n人工预训练 + 人工微调"),
)


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def collect(root: Path) -> dict:
    values = {}
    for prefix, _ in NEW:
        for count in COUNTS:
            train = read(root / "jobs" / f"{prefix}_{count}" / "training_result.json")
            evaluation = read(root / "jobs" / f"evaluate_{prefix}_{count}" / "evaluation_result.json")
            values[(prefix, count)] = {"training": train, "evaluation": evaluation}
    return values


def append_workbook(book_path: Path, run_root: Path, values: dict) -> None:
    wb = openpyxl.load_workbook(book_path)
    ws = wb["Dice对比"]
    old_last = ws.max_column
    # Clarify the earlier exploratory column while preserving its values.
    if old_last >= 12:
        ws.cell(1, 12).value = "实验十四-B · Dice\n纯人工标注（随机初始化 + 固定 BN）"

    header_style = copy.copy(ws.cell(1, old_last)._style)
    header_font = copy.copy(ws.cell(1, old_last).font)
    header_fill = copy.copy(ws.cell(1, old_last).fill)
    header_alignment = copy.copy(ws.cell(1, old_last).alignment)
    data_style = copy.copy(ws.cell(2, old_last)._style)
    data_font = copy.copy(ws.cell(2, old_last).font)
    data_fill = copy.copy(ws.cell(2, old_last).fill)
    data_alignment = copy.copy(ws.cell(2, old_last).alignment)

    new_columns = {}
    for offset, (_, title) in enumerate(NEW, 1):
        column = old_last + offset
        new_columns[NEW[offset - 1][0]] = column
        cell = ws.cell(1, column, title)
        cell._style = copy.copy(header_style)
        cell.font = copy.copy(header_font)
        cell.fill = copy.copy(header_fill)
        cell.alignment = copy.copy(header_alignment)
        ws.column_dimensions[cell.column_letter].width = 27
        cell.comment = Comment(f"来源目录 {run_root}", "实验记录")

    domain_start = {"fives": 2, "drive": 9, "stare": 16}
    for domain, _ in DOMAINS:
        for index, count in enumerate(COUNTS):
            row = domain_start[domain] + index
            for prefix, _ in NEW:
                value = values[(prefix, count)]["evaluation"]["metrics"][domain]["dice"]
                cell = ws.cell(row, new_columns[prefix], value)
                cell._style = copy.copy(ws.cell(row, old_last)._style)
                cell.font = copy.copy(data_font)
                cell.fill = copy.copy(data_fill)
                cell.alignment = copy.copy(data_alignment)
                cell.number_format = "0.0000"

    # Recompute the best Dice highlight across all available result columns.
    for row in range(2, ws.max_row + 1):
        if ws.cell(row, 1).value is None:
            continue
        numeric = [ws.cell(row, column) for column in range(6, ws.max_column + 1)
                   if isinstance(ws.cell(row, column).value, (int, float))]
        if not numeric:
            continue
        best = max(numeric, key=lambda cell: cell.value)
        for cell in numeric:
            cell.fill = PatternFill("solid", fgColor="B7E8D1" if cell.coordinate == best.coordinate
                                    else ("E7F3F0" if row % 2 == 0 else "F4F8FC"))
            cell.font = Font(name="微软雅黑", size=11, bold=cell.coordinate == best.coordinate,
                             color="00543F" if cell.coordinate == best.coordinate else "17354A")

    detail = wb["全部指标"]
    descriptions = dict(NEW)
    for domain, label in DOMAINS:
        for count in COUNTS:
            for prefix, _ in NEW:
                item = values[(prefix, count)]
                metric = item["evaluation"]["metrics"][domain]
                train = item["training"]
                detail.append([
                    descriptions[prefix].replace("\n", " "), count, label,
                    metric.get("dice"), metric.get("iou"), metric.get("cldice"), metric.get("precision"),
                    metric.get("recall"), metric.get("specificity"), metric.get("accuracy"),
                    metric.get("roc_auc"), metric.get("pr_auc"), metric.get("mcc"),
                    train.get("selected_val_dice"), train.get("selected_step"),
                ])
                row = detail.max_row
                for column, cell in enumerate(detail[row], 1):
                    cell._style = copy.copy(detail.cell(row - 1, column)._style)
                    if 4 <= column <= 14:
                        cell.number_format = "0.0000"
    detail.auto_filter.ref = detail.dimensions

    note = wb["说明"]
    start = note.max_row + 2
    note.cell(start, 1, "新增人工对照结果")
    note.cell(start, 1).font = Font(name="微软雅黑", size=12, bold=True, color="00543F")
    note.cell(start + 1, 1, "同 E10 初始化仅人工微调：加载同一个 E10_pretrain 检查点，E14-B 微调阶段只使用人工标注。")
    note.cell(start + 2, 1, "完整人工基线：随机初始化，只使用人工标注完成 23103 步预训练和 8000 步微调。")
    note.cell(start + 3, 1, "0 张在两组中的含义不同。前者保留 E10 检查点，后者使用随机初始化模型。")
    for row in range(start, start + 4):
        note.cell(row, 1).alignment = copy.copy(note["A3"].alignment)
        note.row_dimensions[row].height = 28
    wb.save(book_path)


def write_markdown(book_path: Path, values: dict) -> None:
    wb = openpyxl.load_workbook(book_path, data_only=True)
    ws = wb["Dice对比"]
    method_headers = [str(ws.cell(1, column).value or "").replace("\n", " ")
                      for column in range(6, ws.max_column + 1)]
    lines = [
        "# E10、E11、E14 七档人工标注量结果", "",
        f"结果目录：`{book_path.parent}`", "",
        "旧的随机初始化加固定 BN 结果保留在表中，并已单独标注。新增两组结果分别是同 E10 初始化仅人工微调，以及完整人工基线。", "",
        "| 人工标注数 | 测试域 | " + " | ".join(method_headers) + " |",
        "|---:|---|" + "---:|" * len(method_headers),
    ]
    for row in range(2, 23):
        count = COUNTS[(row - 2) % len(COUNTS)]
        domain_label = ws.cell(row, 3).value
        values_row = []
        for column in range(6, ws.max_column + 1):
            value = ws.cell(row, column).value
            values_row.append(f"{value:.4f}" if isinstance(value, (int, float)) else "—")
        lines.append(f"| {count} | {domain_label} | " + " | ".join(values_row) + " |")
    lines.extend([
        "", "## 新增对照的定义", "",
        "- 同 E10 初始化仅人工微调。加载 E10_pretrain 检查点，E14-B 微调阶段不读取伪标签。",
        "- 完整人工基线。从随机初始化开始，只使用人工标注完成 23103 步预训练和 8000 步微调。",
        "- 0 张在两组中的含义不同。前者保留 E10 检查点，后者使用随机初始化模型。",
    ])
    book_path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--workbook", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    book = args.workbook.resolve()
    values = collect(root)
    append_workbook(book, root, values)
    write_markdown(book, values)
    print(book)


if __name__ == "__main__":
    main()
