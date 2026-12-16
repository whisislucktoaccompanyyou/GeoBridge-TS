"""Export held-out predictions only after all nine students are frozen."""

import csv
import math
import statistics
import time
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from five.common import (
    CFG,
    DATA,
    N,
    OUT,
    PILOT,
    PROJECT,
    STUDENTS,
    atomic_json,
    check,
    folder,
    progress,
    read,
    rows,
    sha256,
    verify_inputs,
    write_manifest,
)

METRICS = "dice iou cldice precision sensitivity specificity accuracy roc_auc pr_auc mcc".split()
DOMAINS = ["DRIVE", "STARE-AH"]
GROUPS = [(e, d) for e in ["E1", "E2", "E3"] for d in DOMAINS] + [
    ("E4", DOMAINS[1]),
    ("E5", DOMAINS[0]),
]
NAMES = dict(
    E1="原图伪标签监督",
    E2="合成图伪标签监督",
    E3="联合五折",
    E4="DRIVE 到 STARE",
    E5="STARE 到 DRIVE",
)


def metrics(m, prob, truth, valid):
    tp, fp, tn, fn = (int(m[k]) for k in ["tp", "fp", "tn", "fn"])
    v = valid > 0
    y = truth[v] > 0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(
        dice=m["dice"],
        iou=m["iou"],
        cldice=m["cldice"],
        precision=m["precision"],
        sensitivity=m["recall"],
        specificity=tn / (tn + fp) if tn + fp else None,
        accuracy=(tp + tn) / len(y) if len(y) else None,
        roc_auc=float(roc_auc_score(y, prob[v])) if y.any() and not y.all() else None,
        pr_auc=m["pr_auc"],
        mcc=(tp * tn - fp * fn) / denom if denom else None,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def evaluate_all():
    from five.train import load_net, DEVICE
    from model.segmentation_core import SegmentationCore, freeze
    from training.evaluation import evaluate, segmentation_metrics

    check(not PILOT, "试跑不评价真实测试集")
    verify_inputs()
    labels = read(DATA / "labels.json")
    splits = read(DATA / "splits.json")
    for j in STUDENTS:
        check(read(folder(j) / "complete.json")["step"] == N, j)
    all_rows = []
    start = time.monotonic()
    for job in STUDENTS:
        net = freeze(load_net(job, "student", SegmentationCore(CFG)))
        for sid in splits[job]["test"]:
            domain = DOMAINS[int(sid.startswith("stare"))]
            label = labels[sid]
            for key, h in [
                ("image_path", "image_sha256"),
                ("gt_mask_path", "gt_sha256"),
                ("fov_path", "fov_sha256"),
            ]:
                check(sha256(label[key]) == label[h], sid)
            dest = OUT / job[:2] / job / domain / sid
            done = dest / "record.json"
            if not done.exists():
                evaluate(net, [label], 256, DEVICE, 0.5, dest)
                prob = np.load(dest / (sid + ".prob.npy"))
                check(np.isfinite(prob).all(), sid)
                with Image.open(label["gt_mask_path"]) as im:
                    truth = np.asarray(im.convert("L"))
                with Image.open(label["fov_path"]) as im:
                    valid = np.asarray(im.convert("L"))
                m = metrics(
                    segmentation_metrics(prob, truth, valid, 0.5), prob, truth, valid
                )
                notes = [k + " 分母为零或无定义" for k, v in m.items() if v is None]
                if valid.all():
                    notes.append("FOV 覆盖全图")
                atomic_json(
                    done,
                    dict(
                        experiment=job[:2],
                        dataset=domain,
                        sample_id=sid,
                        fold=int(job[-1]) if job.startswith("E3") else "—",
                        seed=2026,
                        **m,
                        note="，".join(notes),
                        panel=str((dest / (sid + ".comparison.png")).relative_to(OUT)),
                    ),
                )
            all_rows.append(read(done))
            progress("evaluate", len(all_rows), start)
        del net
    write_manifest(OUT / "records.jsonl", all_rows)
    atomic_json(
        folder("evaluate") / "complete.json",
        dict(count=len(all_rows), sha=sha256(OUT / "records.jsonl")),
    )


def write_csv(path, entries):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)


def aggregate(entries):
    r = {}
    for k in METRICS:
        v = [x[k] for x in entries if x[k] is not None]
        r[k + "_mean"] = statistics.mean(v) if v else None
        r[k + "_sd"] = statistics.stdev(v) if len(v) > 1 else None
        r[k + "_n"] = len(v)
    return r


def fmt(x):
    return "—" if x is None else f"{x:.4f}"


def table(summary, fields):
    t = ["|实验|数据集|" + "|".join(fields) + "|", "|---|---|" + "---|" * len(fields)]
    for s in summary:
        vals = []
        for k in fields:
            val = fmt(s[k + "_mean"])
            if s[k + "_sd"] is not None:
                val += " ± " + fmt(s[k + "_sd"])
            if s[k + "_n"] < s["total"]:
                val += f" ({s[k+'_n']}/{s['total']})"
            vals.append(val)
        t.append(f"|{s['experiment']}|{s['dataset']}|" + "|".join(vals) + "|")
    return "\n".join(t) + "\n"


def workbook(records, deltas):
    from openpyxl import load_workbook

    w = load_workbook(next((PROJECT / "docs").glob("*五组实验与结果表.xlsx")))
    ws = w["逐图记录"]
    for i, r in enumerate(records, 5):
        check(
            [ws.cell(i, j).value for j in (1, 2)] == [r["experiment"], r["dataset"]],
            "Excel 行不匹配",
        )
        for col, key in enumerate(
            ["sample_id", "fold", "seed"] + METRICS + ["tp", "fp", "tn", "fn", "note"],
            3,
        ):
            ws.cell(i, col).value = r[key]
    for e in NAMES:
        for col, value in enumerate(
            [
                N,
                "../shared_data/splits.json",
                N,
                "../" + e + "/seed_2026/",
                e + "/README.md",
            ],
            1,
        ):
            cell = w[e].cell(13, col)
            cell.value = value
            if isinstance(value, str):
                cell.hyperlink = value
    for ws in w:
        for row in ws:
            for c in row:
                if isinstance(c.value, str) and c.data_type != "f":
                    c.value = (
                        c.value.replace("8,000", f"{N:,}")
                        .replace("训练与评估待服务器执行", "已完成")
                        .replace("待服务器回填", "已核验")
                    )
    delta = w.create_sheet("E2减E1")
    delta.append(list(deltas[0]))
    for r in deltas:
        delta.append(list(r.values()))
    delta.freeze_panes = "C2"
    w.calculation.fullCalcOnLoad = True
    w.save(OUT / "五组实验结果.xlsx")


def export():
    check(
        sha256(OUT / "records.jsonl")
        == read(folder("evaluate") / "complete.json")["sha"],
        "记录变更",
    )
    records = rows(OUT / "records.jsonl")
    groups = {}
    summary = []
    ids = read(DATA / "labels.json")
    for e, d in GROUPS:
        group = [r for r in records if (r["experiment"], r["dataset"]) == (e, d)]
        group.sort(key=lambda r: (r["fold"], r["sample_id"]))
        expected = {
            s for s in ids if s.startswith("drive" if d == "DRIVE" else "stare")
        }
        check(len(group) == 20 and {r["sample_id"] for r in group} == expected, e + d)
        groups[e, d] = group
        summary.append(
            dict(experiment=e, dataset=d, total=len(group), **aggregate(group))
        )
    check(len(records) == 160, "逐图总数不符")
    records = sum(groups.values(), [])
    deltas = []
    for d in DOMAINS:
        for a, b in zip(groups["E1", d], groups["E2", d]):
            check(a["sample_id"] == b["sample_id"], "未对齐")
            deltas.append(
                dict(
                    dataset=d,
                    sample_id=a["sample_id"],
                    **{
                        k: b[k] - a[k] if None not in (a[k], b[k]) else None
                        for k in METRICS
                    },
                )
            )
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "per_image.csv", records)
    write_csv(OUT / "E2-E1.csv", deltas)
    workbook(records, deltas)
    head = "# 五组眼底血管分割实验\n\n共 9 个独立学生、8 组分域结果和 160 条逐图预测。按图等权，显示均值 ± 样本标准差，缺失时标明有效图数。\n\n"
    head += table(summary, ["dice", "cldice", "pr_auc"]) + "\n## 相同病例的 E2 − E1\n\n"
    for d in DOMAINS:
        v = [r["dice"] for r in deltas if r["dataset"] == d and r["dice"] is not None]
        head += (
            f"- {d} 的 Dice 平均差 {statistics.mean(v)*100:+.4f} 个百分点，{sum(i>0 for i in v)}/{len(v)} 张提升。\n"
            if v
            else f"- {d} 无有效配对。\n"
        )
    head += "\nE2 的生成使用冻结的 E1 做 GPG。E3 为折外预测，E4、E5 跨域测试。监督条件不同，不据此单独归因于教师。DRIVE 使用官方训练集内标注，STARE 使用 AH 和 RGB 估计视野。\n\n"
    head += "[完整工作簿](五组实验结果.xlsx) · [逐图记录](per_image.csv) · [配对差值](E2-E1.csv) · [统计量与有效数](summary.csv)\n\n"
    for e, title in NAMES.items():
        dest = OUT / e
        dest.mkdir(exist_ok=True, parents=True)
        head += f"- [{e} {title}]({e}/README.md)\n"
        group = [r for r in records if r["experiment"] == e]
        write_csv(dest / "per_image.csv", group)
        text = f"# {e} {title}\n\n[返回总览](../summary.md) · [逐图指标](per_image.csv)\n\n"
        text += table([s for s in summary if s["experiment"] == e], METRICS)
        text += "\n## 逐图预测\n\n对照图从左到右为原图、预测、真值、叠加和误差。误差图中绿色为正确前景、红色为误检、蓝色为漏检。\n\n|数据集|折|病例|Dice|clDice|PR-AUC|备注|\n|---|---|---|---|---|---|---|\n"
        for r in group:
            text += f"|{r['dataset']}|{r['fold']}|[{r['sample_id']}](../{r['panel']})|{fmt(r['dice'])}|{fmt(r['cldice'])}|{fmt(r['pr_auc'])}|{r['note']}|\n"
        (dest / "README.md").write_text(text)
    (OUT / "summary.md").write_text(
        head + "\n## 全部指标\n\n" + table(summary, METRICS)
    )
    atomic_json(
        folder("export") / "complete.json",
        dict(files={p.name: sha256(p) for p in OUT.iterdir() if p.is_file()}),
    )
