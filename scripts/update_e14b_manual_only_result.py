#!/usr/bin/env python3
"""Append E14-B pure-manual results to the E10/E11/E14 workbook."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import openpyxl
from openpyxl.styles import Font, PatternFill


COUNTS = (0, 4, 8, 16, 32, 64, 580)
DOMAINS = (("fives", 2), ("drive", 9), ("stare", 16))
TITLE = "实验十四-B · Dice\n纯人工标注"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--workbook", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    workbook = args.workbook.resolve()
    wb = openpyxl.load_workbook(workbook)
    ws = wb["Dice对比"]

    results = {}
    training = {}
    for count in COUNTS:
        folder = root / "jobs"
        results[count] = read(folder / f"evaluate_E14-B-manual_{count}" / "evaluation_result.json")
        training[count] = read(folder / f"E14-B-manual_{count}" / "training_result.json")

    # Add or reuse the pure-manual column, leaving all existing columns intact.
    column = None
    for cell in ws[1]:
        if "纯人工标注" in str(cell.value):
            column = cell.column
            break
    if column is None:
        column = ws.max_column + 1
        source = ws.cell(1, ws.max_column)
        cell = ws.cell(1, column, TITLE)
        cell._style = copy.copy(source._style)
        cell.font = copy.copy(source.font)
        cell.fill = copy.copy(source.fill)
        cell.alignment = copy.copy(source.alignment)
        ws.column_dimensions[cell.column_letter].width = 21
    row_by_domain_count = {(domain, count): row + index for domain, row in DOMAINS for index, count in enumerate(COUNTS)}
    for domain, _ in DOMAINS:
        for count in COUNTS:
            row = row_by_domain_count[(domain, count)]
            cell = ws.cell(row, column, results[count]["metrics"][domain]["dice"])
            cell.number_format = "0.0000"
            cell.comment = None

    for row in range(2, ws.max_row + 1):
        numeric = [ws.cell(row, col) for col in range(6, ws.max_column + 1)
                   if isinstance(ws.cell(row, col).value, (int, float))]
        if not numeric:
            continue
        best_value = max(cell.value for cell in numeric)
        for cell in numeric:
            best = cell.value == best_value
            cell.fill = PatternFill("solid", fgColor="B7E8D1" if best else ("E7F3F0" if row % 2 == 0 else "F4F8FC"))
            cell.font = Font(name="微软雅黑", size=11, bold=best, color="00543F" if best else "17354A")
    ws.freeze_panes = "A2"

    detail = wb["全部指标"]
    for row in range(detail.max_row, 1, -1):
        if str(detail.cell(row, 1).value or "").startswith("实验十四-B · Dice 纯人工标注"):
            detail.delete_rows(row, 1)
    template = 2
    for domain, label in (("fives", "FIVES · 200 张"), ("drive", "DRIVE · 20 张"), ("stare", "STARE-AH · 20 张")):
        for count in COUNTS:
            m = results[count]["metrics"][domain]
            t = training[count]
            detail.append([TITLE.replace("\n", " "), count, label, m.get("dice"), m.get("iou"), m.get("cldice"),
                           m.get("precision"), m.get("recall"), m.get("specificity"), m.get("accuracy"),
                           m.get("roc_auc"), m.get("pr_auc"), m.get("mcc"), t.get("selected_val_dice"), t.get("selected_step")])
            row = detail.max_row
            for col in range(1, detail.max_column + 1):
                detail.cell(row, col)._style = copy.copy(detail.cell(template, col)._style)
                detail.cell(row, col).alignment = copy.copy(detail.cell(template, col).alignment)
                if 4 <= col <= 14:
                    detail.cell(row, col).number_format = "0.0000"
    detail.freeze_panes = "A2"

    if "说明" in wb.sheetnames:
        note = wb["说明"]
        note.cell(note.max_row + 1, 1, "新增实验十四-B纯人工标注。该组从随机初始化开始，只使用人工标注，固定BN统计量，不使用Kaggle伪标签。")
        note.cell(note.max_row, 1).alignment = copy.copy(note["A3"].alignment)
    wb.save(workbook)
    print(workbook)


if __name__ == "__main__":
    main()
