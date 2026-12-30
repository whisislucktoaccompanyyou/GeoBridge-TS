#!/usr/bin/env python3
"""Append E12, E13 and E15 results to the consolidated E10--E15 tables."""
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
METHODS = (
    ("E12-A", "实验十二-A · Dice\nclDice 微调"),
    ("E12-B", "实验十二-B · Dice\n结构微调"),
    ("E12-C", "实验十二-C · Dice\n误差加权"),
    ("E13-A", "实验十三-A · Dice\n置信度加权"),
    ("E13-B", "实验十三-B · Dice\n软概率标签"),
    ("E15-A", "实验十五-A · Dice\nFR-UNet 随机初始化"),
    ("E15-B", "实验十五-B · Dice\nFR-UNet 直接微调"),
    ("E15-C", "实验十五-C · Dice\nFR-UNet 伪标签再微调"),
)


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def source_for(root: Path, method: str, count: int) -> tuple[Path, Path, str]:
    """Return evaluation path, training/result path and source note."""
    if method in {"E12-A", "E12-B", "E12-C"}:
        if count == 64:
            old = root.parent / "fives_e10_e15_20261222_all_new"
            token = {"E12-A": "E12_A", "E12-B": "E12_B", "E12-C": "E12_C"}[method]
            return (old / "jobs" / f"evaluate_{token}_64" / "evaluation_result.json",
                    old / "jobs" / f"{token}_64" / "training_result.json", "历史 64 张批次")
        token = method
        return (root / "jobs" / f"evaluate_{token}_{count}" / "evaluation_result.json",
                root / "jobs" / f"{token}_{count}" / "training_result.json", "当前多档批次")
    if method in {"E13-A", "E13-B"}:
        if count == 64:
            old = root.parent / "fives_e13_20261223_all_new"
            token = {"E13-A": "E13_A", "E13-B": "E13_B"}[method]
            return (old / "jobs" / f"evaluate_{token}_64" / "evaluation_result.json",
                    old / "jobs" / f"{token}_64" / "training_result.json", "历史 64 张批次")
        token = method
        return (root / "jobs" / f"evaluate_{token}_{count}" / "evaluation_result.json",
                root / "jobs" / f"{token}_{count}" / "training_result.json", "当前多档批次")
    mode = method[-1]
    if count == 64:
        old = root.parent / f"fives_e15_{mode}_20261222"
        return (old / "domain_eval" / "evaluation_result.json", old / "result.json", "历史 E15 64 张批次")
    current = root / "jobs" / f"E15-{mode}_{count}"
    return (current / "domain_evaluation_result.json", current / "result.json", "当前 E15 多档批次")


def load_item(root: Path, method: str, count: int) -> dict:
    evaluation_path, training_path, source_note = source_for(root, method, count)
    evaluation = read(evaluation_path)
    training = read(training_path)
    if method.startswith("E15-"):
        metrics = {domain: value["metrics"] for domain, value in evaluation["domains"].items()}
        selected_step = training.get("step", evaluation.get("checkpoint_step"))
        selected_val = training.get("best_validation_dice", evaluation.get("validation_dice"))
    else:
        metrics = evaluation["metrics"]
        selected_step = training.get("selected_step")
        selected_val = training.get("selected_val_dice")
    return dict(metrics=metrics, training=training, selected_step=selected_step,
                selected_val_dice=selected_val, source_note=source_note)


def update_best(ws) -> None:
    for row in range(2, ws.max_row + 1):
        if ws.cell(row, 1).value is None:
            continue
        cells = [ws.cell(row, col) for col in range(6, ws.max_column + 1)]
        numeric = [cell for cell in cells if isinstance(cell.value, (int, float))]
        if not numeric:
            continue
        best = max(numeric, key=lambda cell: cell.value)
        for cell in numeric:
            is_best = cell.coordinate == best.coordinate
            cell.fill = PatternFill("solid", fgColor="B7E8D1" if is_best else ("E7F3F0" if row % 2 == 0 else "F4F8FC"))
            cell.font = Font(name="微软雅黑", size=11, bold=is_best, color="00543F" if is_best else "17354A")


def append_or_update(root: Path, workbook: Path) -> dict:
    values = {(method, count): load_item(root, method, count) for method, _ in METHODS for count in COUNTS}
    wb = openpyxl.load_workbook(workbook)
    ws = wb["Dice对比"]
    existing = {}
    for method, title in METHODS:
        marker = title.split("\n")[0]
        found = next((cell.column for cell in ws[1] if marker in str(cell.value)), None)
        if found is None:
            found = ws.max_column + 1
            template = ws.cell(1, ws.max_column - 1)
            cell = ws.cell(1, found, title)
            cell._style = copy.copy(template._style)
            cell.font = copy.copy(template.font)
            cell.fill = copy.copy(template.fill)
            cell.alignment = copy.copy(template.alignment)
            ws.column_dimensions[cell.column_letter].width = 25
            cell.comment = Comment("本列由 E12/E13/E15 运行结果追加。", "实验记录")
        existing[method] = found
    starts = {"fives": 2, "drive": 9, "stare": 16}
    for domain, _ in DOMAINS:
        for index, count in enumerate(COUNTS):
            row = starts[domain] + index
            for method, _ in METHODS:
                cell = ws.cell(row, existing[method], values[(method, count)]["metrics"][domain]["dice"])
                cell.number_format = "0.0000"
    update_best(ws)

    detail = wb["全部指标"]
    titles = dict(METHODS)
    for row in range(detail.max_row, 1, -1):
        if any(str(detail.cell(row, 1).value or "").startswith(titles[m].replace("\n", " ")) for m, _ in METHODS):
            detail.delete_rows(row, 1)
    template_row = 2
    for domain, label in DOMAINS:
        for count in COUNTS:
            for method, _ in METHODS:
                item = values[(method, count)]
                metric = item["metrics"][domain]
                detail.append([
                    titles[method].replace("\n", " "), count, label,
                    metric.get("dice"), metric.get("iou"), metric.get("cldice"), metric.get("precision"),
                    metric.get("recall"), metric.get("specificity"), metric.get("accuracy"),
                    metric.get("roc_auc"), metric.get("pr_auc"), metric.get("mcc"),
                    item["selected_val_dice"], item["selected_step"],
                ])
                row = detail.max_row
                for col in range(1, 16):
                    detail.cell(row, col)._style = copy.copy(detail.cell(template_row, col)._style)
                    if 4 <= col <= 14:
                        detail.cell(row, col).number_format = "0.0000"
    detail.auto_filter.ref = detail.dimensions

    note = wb["说明"]
    start = note.max_row + 2
    note.cell(start, 1, "E12、E13、E15 补充结果")
    note.cell(start, 1).font = Font(name="微软雅黑", size=12, bold=True, color="00543F")
    note.cell(start + 1, 1, "E12 和 E13 的 64 张结果来自历史 64 张批次，其余数量来自当前七档批次。")
    note.cell(start + 2, 1, "E15 的 64 张结果来自 runs/fives_e15_A/B/C_20261222，其余数量来自当前多档批次。")
    for row in range(start, start + 3):
        note.cell(row, 1).alignment = copy.copy(note["A3"].alignment)
        note.row_dimensions[row].height = 30
    wb.save(workbook)
    return values


def write_markdown(workbook: Path) -> None:
    wb = openpyxl.load_workbook(workbook, data_only=True)
    ws = wb["Dice对比"]
    headers = [str(ws.cell(1, col).value or "").replace("\n", " ") for col in range(6, ws.max_column + 1)]
    lines = [
        "# E10 至 E15 七档人工标注量结果", "",
        f"结果目录：`{workbook.parent}`", "",
        "表中包含 E10 至 E15、随机初始化固定 BN 探索结果，以及完整人工标注对照结果。",
        "E12、E13、E15 的 64 张结果来自历史 64 张实验目录，其余档位来自当前多档批次。", "",
        "| 人工标注数 | 测试域 | " + " | ".join(headers) + " |",
        "|---:|---|" + "---:|" * len(headers),
    ]
    counts = (0, 4, 8, 16, 32, 64, 580)
    for row in range(2, 23):
        count = counts[(row - 2) % 7]
        domain = ws.cell(row, 3).value
        vals = []
        for col in range(6, ws.max_column + 1):
            value = ws.cell(row, col).value
            vals.append(f"{value:.4f}" if isinstance(value, (int, float)) else "—")
        lines.append(f"| {count} | {domain} | " + " | ".join(vals) + " |")
    lines.extend(["", "## 数据来源说明", "", "- 当前多档批次包含 0、4、8、16、32、580 张。",
                  "- E12、E13、E15 的 64 张结果来自历史运行目录，已经补入 64 张行。",
                  "- 所有三域 Dice 均使用 FIVES、DRIVE、STARE-AH 原图坐标评估结果。"])
    workbook.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--workbook", type=Path, required=True)
    args = parser.parse_args()
    workbook = args.workbook.resolve()
    append_or_update(args.run_dir.resolve(), workbook)
    write_markdown(workbook)
    print(workbook)


if __name__ == "__main__":
    main()
