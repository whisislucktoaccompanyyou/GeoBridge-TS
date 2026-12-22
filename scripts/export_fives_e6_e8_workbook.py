#!/usr/bin/env python3
"""Export the FIVES E6-E8 report as a readable Excel workbook."""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
import shutil
import sys

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo


ROOT = Path(__file__).resolve().parents[1]
RUN = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "runs/fives_e6_e8_20261221_initial"
REPORT = RUN / "reports/summary.csv"
OUT = RUN / "reports/FIVES_E6_E8_实验总表.xlsx"

TEAL = "176D75"
TEAL_DARK = "10545D"
LIGHT_BLUE = "F1F6FC"
LIGHT_GREEN = "E5F4EF"
BEST_GREEN = "B7E8D1"
TEXT = "153549"
WHITE = "FFFFFF"
ORANGE = "FFF0D9"
THIN_TEAL = Side(style="thin", color="9BC4C2")
GROUP_LINE = Side(style="medium", color="73ADA8")


def read_rows():
    with REPORT.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def target_label(domain):
    return {"fives": "FIVES · 200 张", "drive": "DRIVE · 20 张",
            "stare": "STARE-AH · 20 张"}[domain]


def human_label(count):
    return f"FIVES · {count} 张"


def style_sheet(ws, widths, freeze="A3"):
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 90
    ws.freeze_panes = freeze
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_options.horizontalCentered = True
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    for index, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(index)].width = width


def fill(color):
    return PatternFill("solid", fgColor=color)


def set_header(cell, color=TEAL):
    cell.fill = fill(color)
    cell.font = Font(name="微软雅黑", size=11, bold=True, color=WHITE)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = Border(bottom=THIN_TEAL)


def set_body(cell, row_number, left=False):
    cell.fill = fill(LIGHT_BLUE if row_number % 2 == 0 else LIGHT_GREEN)
    cell.font = Font(name="微软雅黑", size=10.5, color=TEXT)
    cell.alignment = Alignment(horizontal="left" if left else "center", vertical="center", wrap_text=True)
    cell.border = Border(bottom=THIN_TEAL)


def add_table(ws, ref, name):
    table = Table(displayName=name, ref=ref)
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showFirstColumn=False,
                                          showLastColumn=False, showRowStripes=False,
                                          showColumnStripes=False)
    ws.add_table(table)


def build_total(wb, rows):
    ws = wb.active
    ws.title = "总表"
    ws.merge_cells("A1:J1")
    ws["A1"] = "FIVES 实验六至八结果总表（单种子初筛）"
    ws["A1"].fill = fill(TEAL_DARK)
    ws["A1"].font = Font(name="微软雅黑", size=15, bold=True, color=WHITE)
    ws["A1"].alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 30
    headers = [
        "人工训练\n（标注张数）", "源域验证", "目标测试",
        "E6 伪标签池\n920 对新 part_01", "E7 伪标签池\n1840 对（新+旧）",
        "E8 伪标签池\n920 对新 part_01", "E6 · Dice", "E7 · Dice", "E8 · Dice", "本行最佳"
    ]
    for col, header in enumerate(headers, 1):
        cell = ws.cell(2, col, header)
        set_header(cell, TEAL if col < 7 else TEAL_DARK)
    ws.row_dimensions[2].height = 44
    style_sheet(ws, [19, 17, 19, 23, 25, 23, 13, 13, 13, 16])

    order = {"fives": 0, "drive": 1, "stare": 2}
    rows = sorted(rows, key=lambda r: (order[r["domain"]], int(r["count"]), r["method"]))
    # Keep one row per domain and human count, with the three methods side by side.
    grouped = {}
    for row in rows:
        grouped.setdefault((row["domain"], int(row["count"])), {})[row["method"]] = row
    row_number = 3
    for (domain, count), methods in sorted(grouped.items(), key=lambda x: (order[x[0][0]], x[0][1])):
        scores = [as_float(methods.get(method, {}).get("dice")) for method in ("E6", "E7", "E8")]
        best = max((score for score in scores if score is not None), default=None)
        values = [human_label(count), "FIVES · 20 张", target_label(domain),
                  "Kaggle 原图 920 张\n新 part_01 伪标签",
                  "Kaggle 原图 1,840 张\n920 新 + 920 旧伪标签",
                  "Kaggle 原图 920 张\n新 part_01 伪标签"]
        values.extend(scores)
        best_method = next((method for method, score in zip(("E6", "E7", "E8"), scores)
                            if score == best), "")
        values.append(best_method)
        for col, value in enumerate(values, 1):
            cell = ws.cell(row_number, col, value)
            set_body(cell, row_number, left=col in (1, 2, 3, 4, 5, 6, 10))
            if col in (7, 8, 9) and value is not None:
                cell.number_format = "0.0000"
                if value == best:
                    cell.fill = fill(BEST_GREEN)
                    cell.font = Font(name="微软雅黑", size=11, bold=True, color="00543F")
            if col == 10:
                cell.font = Font(name="微软雅黑", size=10.5, bold=True, color="00543F")
        if count == 4:
            for cell in ws[row_number]:
                cell.border = Border(top=GROUP_LINE, bottom=THIN_TEAL)
        ws.row_dimensions[row_number].height = 38
        row_number += 1
    add_table(ws, f"A2:J{row_number - 1}", "FivesE6E8Total")
    ws.auto_filter.ref = f"A2:J{row_number - 1}"
    ws.print_title_rows = "1:2"
    ws.print_area = f"A1:J{row_number - 1}"
    return ws


def build_detail(wb, rows):
    ws = wb.create_sheet("详细指标")
    headers = ["目标测试", "人工训练", "方法", "Dice", "Precision", "Recall", "clDice", "PR AUC",
               "选中步数", "证据", "主分析"]
    for col, header in enumerate(headers, 1):
        set_header(ws.cell(1, col, header), TEAL)
    ws.row_dimensions[1].height = 30
    style_sheet(ws, [19, 16, 12, 12, 13, 12, 12, 12, 13, 12, 12], freeze="A2")
    order = {"fives": 0, "drive": 1, "stare": 2}
    for index, row in enumerate(sorted(rows, key=lambda r: (order[r["domain"]], int(r["count"]), r["method"])), 2):
        values = [target_label(row["domain"]), human_label(int(row["count"])), row["method"]]
        for key in ("dice", "precision", "recall", "cldice", "pr_auc"):
            values.append(as_float(row[key]))
        values.extend([row["selected_steps"], row["evidence"], "是" if row["primary"] == "True" else ""])
        for col, value in enumerate(values, 1):
            cell = ws.cell(index, col, value)
            set_body(cell, index, left=col in (1, 2, 3, 9, 10, 11))
            if 4 <= col <= 8 and value is not None:
                cell.number_format = "0.0000"
        ws.row_dimensions[index].height = 22
    add_table(ws, f"A1:K{ws.max_row}", "FivesE6E8Detail")
    ws.auto_filter.ref = f"A1:K{ws.max_row}"
    ws.print_title_rows = "1:1"
    ws.print_area = f"A1:K{ws.max_row}"
    return ws


def build_notes(wb, run, rows):
    ws = wb.create_sheet("说明")
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 105
    ws["A1"] = "项目"
    ws["B1"] = "说明"
    set_header(ws["A1"], TEAL)
    set_header(ws["B1"], TEAL)
    notes = [
        ("运行状态", "真实数据运行，27/27 个任务完成，结束时间为 2026-12-21 21:56:47。"),
        ("结果性质", "固定训练种子 2026 的单种子初筛结果。报告中的区间是病例重抽样区间。"),
        ("E6", "920 对新 part_01 原图和伪标签，预训练目标包含分割、骨架和内部距离。"),
        ("E7", "E6 的 920 对新标签，加上筛选出的 920 对旧标签，共 1,840 对。"),
        ("E8", "与 E6 使用完全相同的 920 对新标签，预训练只使用分割目标。"),
        ("模型选择", "每个方法和标注量按 FIVES 验证集选择模型，表中的 Dice 来自目标测试集。"),
        ("未验证项目", "教师 T 未导入，人工 H 对照未启用，因此 T 和 H 的联合比较显示为未验证。"),
        ("主分析", "主分析行是 FIVES、E6、64 张人工训练。该行 Dice 为 0.7934。"),
        ("源文件", str(run / "reports/summary.csv")),
    ]
    for row_number, (name, text) in enumerate(notes, 2):
        ws.cell(row_number, 1, name)
        ws.cell(row_number, 2, text)
        for col in (1, 2):
            cell = ws.cell(row_number, col)
            set_body(cell, row_number, left=col == 1)
            if col == 1:
                cell.font = Font(name="微软雅黑", size=10.5, bold=True, color=TEXT)
        ws.row_dimensions[row_number].height = 31
    ws.freeze_panes = "A2"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_area = f"A1:B{ws.max_row}"
    return ws


def main():
    if not REPORT.is_file():
        raise SystemExit(f"找不到报告 {REPORT}")
    rows = read_rows()
    wb = Workbook()
    build_total(wb, rows)
    build_detail(wb, rows)
    build_notes(wb, RUN, rows)
    wb.properties.title = "FIVES 实验六至八结果总表"
    wb.properties.subject = "GeoBridge-TS E6 E7 E8"
    wb.properties.creator = "GeoBridge-TS"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    # A short alias in the project summary folder is convenient for opening.
    alias = ROOT / "实验结果汇总/FIVES_E6_E8_实验总表.xlsx"
    alias.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT, alias)
    print(OUT)
    print(alias)


if __name__ == "__main__":
    main()
