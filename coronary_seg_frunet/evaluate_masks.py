"""
Standalone binary vessel segmentation evaluator (Dice, IoU, Precision, Recall, Specificity, Accuracy).

Binarization protocol: PIL.Image.open(...).convert("L") > 127 -> {0, 1}.
"""

import argparse
import csv
from pathlib import Path
import numpy as np
from PIL import Image


def compute_metrics(pred_path: Path, gt_path: Path) -> dict:
    pred_im = Image.open(pred_path).convert("L")
    gt_im = Image.open(gt_path).convert("L")
    if pred_im.size != gt_im.size:
        raise ValueError(f"Size mismatch for {pred_path.name} ({pred_im.size}) vs {gt_path.name} ({gt_im.size})")

    pred = (np.asarray(pred_im) > 127).astype(np.uint8)
    gt = (np.asarray(gt_im) > 127).astype(np.uint8)

    tp = int(np.sum((pred == 1) & (gt == 1)))
    fp = int(np.sum((pred == 1) & (gt == 0)))
    fn = int(np.sum((pred == 0) & (gt == 1)))
    tn = int(np.sum((pred == 0) & (gt == 0)))

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Dice": (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0,
        "IoU": tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0,
        "Precision": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        "Recall": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "Specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "Accuracy": (tp + tn) / (tp + tn + fp + fn),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate binary vessel masks against ground truth")
    parser.add_argument("--pred_dir", type=str, required=True, help="Directory with predicted masks")
    parser.add_argument("--gt_dir", type=str, required=True, help="Directory with ground-truth masks")
    parser.add_argument("--pred_pattern", type=str, default="pred_{id}.png", help="Pred filename template")
    parser.add_argument("--gt_pattern", type=str, default="angio{id}ok.png", help="GT filename template")
    parser.add_argument("--ids", type=str, nargs="+", default=["1", "2", "3", "4", "5"], help="Sample IDs to evaluate")
    parser.add_argument("--save_csv", type=str, default=None, help="Optional CSV output path")
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)
    rows = []

    for sid in args.ids:
        p_file = pred_dir / args.pred_pattern.format(id=sid)
        g_file = gt_dir / args.gt_pattern.format(id=sid)
        m = compute_metrics(p_file, g_file)
        m["ID"] = sid
        m["Pred_File"] = p_file.name
        m["GT_File"] = g_file.name
        rows.append(m)

    mean_row = {
        "ID": "Mean",
        "Pred_File": "-",
        "GT_File": "-",
        "TP": int(round(np.mean([r["TP"] for r in rows]))),
        "FP": int(round(np.mean([r["FP"] for r in rows]))),
        "FN": int(round(np.mean([r["FN"] for r in rows]))),
        "TN": int(round(np.mean([r["TN"] for r in rows]))),
    }
    for k in ["Dice", "IoU", "Precision", "Recall", "Specificity", "Accuracy"]:
        mean_row[k] = float(np.mean([r[k] for r in rows]))

    all_rows = rows + [mean_row]
    header = f"{'ID':<8} {'Dice':>8} {'IoU':>8} {'Prec':>8} {'Recall':>8} {'Spec':>8} {'Acc':>8}"
    print(header)
    print("-" * len(header))
    for r in all_rows:
        print(
            f"{r['ID']:<8} {r['Dice']:>8.4f} {r['IoU']:>8.4f} {r['Precision']:>8.4f} "
            f"{r['Recall']:>8.4f} {r['Specificity']:>8.4f} {r['Accuracy']:>8.4f}"
        )

    if args.save_csv:
        cols = ["ID", "Pred_File", "GT_File", "Dice", "IoU", "Precision", "Recall", "Specificity", "Accuracy", "TP", "FP", "FN", "TN"]
        with open(args.save_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in all_rows:
                out = dict(r)
                for k in ["Dice", "IoU", "Precision", "Recall", "Specificity", "Accuracy"]:
                    out[k] = f"{r[k]:.6f}"
                w.writerow(out)
        print(f"[OK] Saved CSV report -> {args.save_csv}")


if __name__ == "__main__":
    main()
