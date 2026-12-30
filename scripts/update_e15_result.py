#!/usr/bin/env python3
"""Write completed E15 three-domain metrics into the existing workbook."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import openpyxl
from openpyxl.styles import Font, PatternFill


DOMAINS = [
    ("fives", "FIVES · 200 张", 2),
    ("drive", "DRIVE · 20 张", 3),
    ("stare", "STARE-AH · 20 张", 4),
]
MODES = {
    "A": "实验十五-A FR-UNet 随机初始化",
    "B": "实验十五-B FR-UNet 直接微调",
    "C": "实验十五-C FR-UNet 伪标签再微调",
}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def find_column(ws, text: str) -> int:
    for cell in ws[1]:
        if text in str(cell.value):
            return cell.column
    raise KeyError(f"找不到列 {text}")


def update_best_highlighting(ws) -> None:
    for row in range(2, 5):
        cells = [ws.cell(row, col) for col in range(6, ws.max_column + 1)]
        numeric = [cell for cell in cells if isinstance(cell.value, (int, float))]
        if not numeric:
            continue
        best = max(cell.value for cell in numeric)
        for cell in numeric:
            is_best = cell.value == best
            cell.fill = PatternFill("solid", fgColor="B7E8D1" if is_best else ("E7F3F0" if row % 2 else "F4F8FC"))
            cell.font = Font(name="微软雅黑", size=11, bold=is_best, color="00543F" if is_best else "17354A")


def update_detail_sheet(wb, results: dict, validation: dict) -> None:
    ws = wb["全部指标"]
    # Keep this operation idempotent when the script is rerun.
    for row in range(ws.max_row, 1, -1):
        if str(ws.cell(row, 1).value or "").startswith("实验十五"):
            ws.delete_rows(row, 1)
    template_row = min(2, ws.max_row)
    for mode, title in MODES.items():
        for domain, label, _ in DOMAINS:
            metrics = results[mode]["domains"][domain]["metrics"]
            ws.append([
                title,
                label,
                metrics.get("dice"),
                metrics.get("iou"),
                metrics.get("cldice"),
                metrics.get("precision"),
                metrics.get("recall"),
                metrics.get("specificity"),
                metrics.get("accuracy"),
                metrics.get("roc_auc"),
                metrics.get("pr_auc"),
                metrics.get("mcc"),
                validation[mode].get("best_validation_dice"),
                results[mode].get("checkpoint_step"),
            ])
            row = ws.max_row
            for col in range(1, ws.max_column + 1):
                ws.cell(row, col)._style = copy.copy(ws.cell(template_row, col)._style)
                ws.cell(row, col).alignment = copy.copy(ws.cell(template_row, col).alignment)
                if 3 <= col <= 13:
                    ws.cell(row, col).number_format = "0.0000"


def update_validation_sheet(wb, results: dict) -> None:
    if "E15验证结果" not in wb.sheetnames:
        return
    ws = wb["E15验证结果"]
    for row in range(2, ws.max_row + 1):
        mode = str(ws.cell(row, 1).value or "").replace("E15-", "")
        if mode in results and ws.max_column >= 6:
            ws.cell(row, 6).value = "验证集结果，三域测试 Dice 已写入 Dice对比 和 全部指标"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path, help="包含 fives_e15_A/B/C_20261222 的父目录")
    parser.add_argument("--workbook", type=Path)
    args = parser.parse_args()
    parent = args.run_dir.resolve()
    workbook = (args.workbook or parent / "E10_E14结果汇总.xlsx").resolve()
    wb = openpyxl.load_workbook(workbook)
    ws = wb["Dice对比"]

    results = {}
    validation = {}
    for mode in MODES:
        result_path = parent.parent / f"fives_e15_{mode}_20261222" / "domain_eval" / "evaluation_result.json"
        validation_path = parent.parent / f"fives_e15_{mode}_20261222" / "result.json"
        results[mode] = read(result_path)
        validation[mode] = read(validation_path)

    columns = {mode: find_column(ws, f"实验十五-{mode}") for mode in MODES}
    for mode, col in columns.items():
        for domain, _, row in DOMAINS:
            ws.cell(row, col).value = results[mode]["domains"][domain]["metrics"]["dice"]
            ws.cell(row, col).number_format = "0.0000"
            ws.cell(row, col).comment = None
    update_best_highlighting(ws)
    update_detail_sheet(wb, results, validation)
    update_validation_sheet(wb, results)
    wb.save(workbook)

    # Keep the companion Markdown table in sync with the workbook.
    md = workbook.with_suffix(".md")
    lines = md.read_text(encoding="utf-8").rstrip() if md.exists() else ""
    section = [
        "",
        "## E15 三域测试结果",
        "",
        "E15 使用选中的 FR-UNet 检查点，在原图坐标计算 Dice。",
        "",
        "| 测试域 | E15-A | E15-B | E15-C |",
        "|---|---:|---:|---:|",
    ]
    for domain, label, _ in DOMAINS:
        section.append("| " + label + " | " + " | ".join(f'{results[m]["domains"][domain]["metrics"]["dice"]:.4f}' for m in MODES) + " |")
    md.write_text(lines + "\n" + "\n".join(section) + "\n", encoding="utf-8")
    print(workbook)


if __name__ == "__main__":
    main()
