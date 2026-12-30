#!/usr/bin/env python3
"""Export the completed E10, E11 and E14 count sweep in the workbook style."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


COUNTS = (0, 4, 8, 16, 32, 64, 580)
DOMAINS = (("fives", "FIVES · 200 张"), ("drive", "DRIVE · 20 张"), ("stare", "STARE-AH · 20 张"))
METHODS = (
    ("E10", "实验十 · Dice\n伪标签预训练后微调"),
    ("E11-A", "实验十一-A · Dice\n768 分辨率"),
    ("E11-B", "实验十一-B · Dice\n1024 分辨率"),
    ("E14-A", "实验十四-A · Dice\n逐步解冻"),
    ("E14-B", "实验十四-B · Dice\n固定 BN 统计"),
    ("E14-C", "实验十四-C · Dice\n混合微调"),
)
TEAL = "176F75"
WHITE = "FFFFFF"
LIGHT = "E7F3F0"
PALE = "F4F8FC"
GREEN = "B7E8D1"
TEXT = "17354A"
BEST = "00543F"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def source_folder(root: Path, method: str, count: int) -> Path:
    if count != 64:
        return root
    old = {
        "E10": root.parent / "fives_e10_e15_20261222_all_new",
        "E11-A": root.parent / "fives_e11_A_20261222_all_new",
        "E11-B": root.parent / "fives_e11_B_20261222_all_new",
        "E14-A": root.parent / "fives_e10_e15_20261222_all_new",
        "E14-B": root.parent / "fives_e10_e15_20261222_all_new",
        "E14-C": root.parent / "fives_e10_e15_20261222_all_new",
    }
    return old[method]


def collect(root: Path) -> dict:
    result = {}
    for method, _ in METHODS:
        for count in COUNTS:
            folder = source_folder(root, method, count)
            job_method = method.replace("-", "_") if count == 64 and method.startswith("E14-") else method
            path = folder / "jobs" / f"evaluate_{job_method}_{count}" / "evaluation_result.json"
            if not path.is_file():
                raise FileNotFoundError(f"缺少已完成评估 {path}")
            train_path = folder / "jobs" / f"{job_method}_{count}" / "training_result.json"
            result[(method, count)] = {"evaluation": read(path), "training": read(train_path)}
    return result


def style_header(cell, size=11):
    cell.fill = PatternFill("solid", fgColor=TEAL)
    cell.font = Font(name="微软雅黑", size=size, bold=True, color=WHITE)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def style_data(cell, row):
    cell.fill = PatternFill("solid", fgColor=LIGHT if row % 2 == 0 else PALE)
    cell.font = Font(name="微软雅黑", size=11, color=TEXT)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def build_book(root: Path, values: dict, output: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Dice对比"
    ws.sheet_view.showGridLines = False
    # Keep only the header row visible. All columns should move with the
    # horizontal scrollbar.
    ws.freeze_panes = "A2"
    headers = [
        "人工训练", "源域验证", "目标测试", "Kaggle 原图\n实验十至十四", "大模型伪标签\n实验十至十四",
    ] + [title for _, title in METHODS]
    ws.append(headers)
    widths = [17, 17, 20, 18, 20] + [21] * len(METHODS)
    for index, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(index)].width = width
    ws.row_dimensions[1].height = 62
    for cell in ws[1]:
        style_header(cell)

    row = 2
    for domain, domain_label in DOMAINS:
        for count in COUNTS:
            dice = [values[(method, count)]["evaluation"]["metrics"][domain]["dice"] for method, _ in METHODS]
            data = [
                f"FIVES · {count} 张", "FIVES · 20 张", domain_label,
                "各 7,701 张", "各 7,701 张",
            ] + dice
            ws.append(data)
            for col, cell in enumerate(ws[row], 1):
                style_data(cell, row)
                if col >= 6:
                    cell.number_format = "0.0000"
            best_col = 6 + max(range(len(dice)), key=lambda i: dice[i])
            best_cell = ws.cell(row, best_col)
            best_cell.fill = PatternFill("solid", fgColor=GREEN)
            best_cell.font = Font(name="微软雅黑", size=11, bold=True, color=BEST)
            ws.row_dimensions[row].height = 28
            row += 1
        # A thin separator at the end of each target domain group.
        for cell in ws[row - 1]:
            cell.border = Border(bottom=Side(style="thin", color="73ADA8"))

    for r in range(2, ws.max_row + 1):
        ws.cell(r, 1).border = Border(left=Side(style="thin", color="73ADA8"),
                                      bottom=ws.cell(r, 1).border.bottom)
    ws.auto_filter.ref = ws.dimensions
    ws.print_area = ws.dimensions
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.sheet_properties.pageSetUpPr.fitToPage = True

    detail = wb.create_sheet("全部指标")
    detail.sheet_view.showGridLines = False
    detail.freeze_panes = "A2"
    columns = ["实验", "人工标注数", "测试域", "Dice", "IoU", "clDice", "Precision", "Recall",
               "Specificity", "Accuracy", "ROC-AUC", "PR-AUC", "MCC", "验证 Dice", "选中步数"]
    detail.append(columns)
    for cell in detail[1]:
        style_header(cell, size=10)
    detail.row_dimensions[1].height = 42
    descriptions = dict(METHODS)
    for domain, domain_label in DOMAINS:
        for count in COUNTS:
            for method, _ in METHODS:
                item = values[(method, count)]
                metric = item["evaluation"]["metrics"][domain]
                train = item["training"]
                detail.append([
                    descriptions[method].replace("\n", " "), count, domain_label,
                    metric.get("dice"), metric.get("iou"), metric.get("cldice"), metric.get("precision"),
                    metric.get("recall"), metric.get("specificity"), metric.get("accuracy"),
                    metric.get("roc_auc"), metric.get("pr_auc"), metric.get("mcc"),
                    train.get("selected_val_dice"), train.get("selected_step"),
                ])
                r = detail.max_row
                for c, cell in enumerate(detail[r], 1):
                    style_data(cell, r)
                    if 4 <= c <= 14:
                        cell.number_format = "0.0000"
    for c in range(1, len(columns) + 1):
        detail.column_dimensions[get_column_letter(c)].width = 18 if c < 4 else 14
    detail.auto_filter.ref = detail.dimensions

    note = wb.create_sheet("说明")
    note.sheet_view.showGridLines = False
    note.column_dimensions["A"].width = 110
    note["A1"] = "E10、E11、E14 七档人工标注量结果"
    style_header(note["A1"], size=13)
    note.row_dimensions[1].height = 30
    note["A3"] = "标注量包含 0、4、8、16、32、580 张。0 张表示保留对应伪标签预训练检查点，不进行人工标注微调。"
    note["A4"] = "测试域为 FIVES 200 张、DRIVE 20 张和 STARE-AH 20 张，表中数值为原图坐标 Dice。"
    note["A5"] = f"结果目录 {root}"
    for r in range(3, 6):
        note.cell(r, 1).alignment = Alignment(wrap_text=True, vertical="top")
        note.row_dimensions[r].height = 28
    wb.save(output)


def write_markdown(root: Path, values: dict, path: Path) -> None:
    lines = [
        "# E10、E11、E14 七档人工标注量结果", "",
        f"结果目录：`{root}`", "",
        "0 张表示保留伪标签预训练检查点，不进行人工标注微调。", "",
        "| 人工标注数 | 测试域 | " + " | ".join(method for method, _ in METHODS) + " |",
        "|---:|---|" + "---:|" * len(METHODS),
    ]
    for domain, label in DOMAINS:
        for count in COUNTS:
            numbers = [f'{values[(method, count)]["evaluation"]["metrics"][domain]["dice"]:.4f}' for method, _ in METHODS]
            lines.append(f"| {count} | {label} | " + " | ".join(numbers) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    output = (args.output or root / "E10_E11_E14_0_4_8_16_32_64_580结果汇总.xlsx").resolve()
    values = collect(root)
    build_book(root, values, output)
    write_markdown(root, values, output.with_suffix(".md"))
    print(output)


if __name__ == "__main__":
    main()
