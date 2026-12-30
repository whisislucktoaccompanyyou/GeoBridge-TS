#!/usr/bin/env python3
"""Evaluate one completed E15 FR-UNet checkpoint on the three native test domains.

E15 training uses grayscale per-image min/max normalization and a 512x512
letterbox.  Predictions are restored to each image's native coordinates before
the metrics are computed, matching the other FIVES experiment evaluations.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "third_party/FR-UNet"))
from models.fr_unet import FR_UNet

sys.path.insert(0, str(PROJECT))
from data.paired_pseudo import restore_probability, transform_info
from training.evaluation import segmentation_metrics


DOMAIN_FILES = {
    "fives": "fives_test",
    "drive": "drive_test",
    "stare": "stare_test",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def prepare_image(row: dict, side: int) -> tuple[np.ndarray, dict, tuple[int, int]]:
    with Image.open(row["image_path"]) as raw:
        image = ImageOps.exif_transpose(raw).convert("L")
    width, height = image.size
    info = transform_info(width, height, side)
    array = np.asarray(image, dtype=np.float32)
    array = (array - float(array.min())) / max(1.0, float(array.max() - array.min()))
    resized = np.asarray(
        Image.fromarray(array, mode="F").resize(
            (info["width"], info["height"]), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )
    canvas = np.zeros((side, side), dtype=np.float32)
    canvas[info["top"] : info["top"] + info["height"], info["left"] : info["left"] + info["width"]] = resized
    return canvas, info, (width, height)


def native_array(path: str, expected_size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("L")
        if image.size != expected_size:
            raise ValueError(f"尺寸不匹配 {path}: {image.size} != {expected_size}")
        return np.asarray(image, dtype=np.uint8)


def mean_metrics(rows: list[dict]) -> dict:
    result = {}
    for key in rows[0]:
        if key == "sample_id":
            continue
        values = [row[key] for row in rows if row[key] is not None]
        result[key] = float(np.mean(values)) if values else None
    return result


def metric_record(item: tuple[dict, np.ndarray, np.ndarray, np.ndarray]) -> dict:
    row, probability, mask, valid = item
    return {"sample_id": row["sample_id"], **segmentation_metrics(probability, mask, valid, 0.5)}


@torch.inference_mode()
def evaluate_domain(net: torch.nn.Module, rows: list[dict], device: torch.device, side: int, batch_size: int) -> tuple[list[dict], dict]:
    records: list[dict] = []
    # Skeletonization, connected-component analysis and AUC ranking dominate
    # E15 evaluation time. They are independent per image, so use CPU workers
    # while keeping model inference batched on the selected GPU.
    with ThreadPoolExecutor(max_workers=8) as metrics_pool:
        for start in range(0, len(rows), batch_size):
            group = rows[start : start + batch_size]
            canvases, infos, sizes = [], [], []
            for row in group:
                canvas, info, size = prepare_image(row, side)
                canvases.append(canvas)
                infos.append(info)
                sizes.append(size)
            inputs = torch.from_numpy(np.stack(canvases)[:, None]).to(device=device, dtype=torch.float32)
            probabilities = net(inputs).sigmoid().float().cpu()
            items = []
            for index, row in enumerate(group):
                probability = restore_probability(probabilities[index : index + 1], infos[index])
                mask = native_array(row["gt_mask_path"], sizes[index])
                valid = native_array(row["fov_path"], sizes[index]) if row.get("fov_path") else np.ones_like(mask, dtype=np.uint8) * 255
                items.append((row, probability, mask, valid))
            records.extend(metrics_pool.map(metric_record, items))
    return records, mean_metrics(records)


def write_domain_output(folder: Path, records: list[dict], summary: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (folder / "summary.json").write_text(
        json.dumps(
            {
                "equal_image_mean": summary,
                "defined_samples": {key: sum(row[key] is not None for row in records) for key in records[0] if key != "sample_id"},
                "total_samples": len(records),
                "threshold": 0.5,
                "coordinate_frame": "native_exif_transposed_original",
                "preprocessing": "E15 grayscale per-image min-max + 512 letterbox",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices="ABC", required=True)
    parser.add_argument("--prepared", type=Path, default=PROJECT / "runs/fives_e10_e15_20261222_all_new/data/prepared.json")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--side", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    prepared = json.loads(args.prepared.read_text(encoding="utf-8"))
    run_dir = (args.run_dir or PROJECT / f"runs/fives_e15_{args.mode}_20261222").resolve()
    checkpoint = run_dir / "selected.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    net = FR_UNet().to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net.load_state_dict(state["state_dict"], strict=True)
    net.eval()

    output_root = run_dir / "domain_eval"
    output_root.mkdir(parents=True, exist_ok=True)
    result = {
        "mode": args.mode,
        "checkpoint": str(checkpoint),
        "checkpoint_step": state.get("step"),
        "validation_dice": state.get("validation_dice"),
        "side": args.side,
        "threshold": 0.5,
        "coordinate_frame": "native_exif_transposed_original",
        "preprocessing": "E15 grayscale per-image min-max + 512 letterbox",
        "domains": {},
    }
    for domain, key in DOMAIN_FILES.items():
        rows = read_jsonl(Path(prepared["paths"][key]))
        records, summary = evaluate_domain(net, rows, device, args.side, args.batch_size)
        write_domain_output(output_root / domain, records, summary)
        result["domains"][domain] = {"samples": len(records), "metrics": summary}
        print(f"E15-{args.mode} {domain}: {len(records)} samples, Dice={summary['dice']:.10f}", flush=True)

    (output_root / "evaluation_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    # A top-level copy makes the result easy to discover beside result.json.
    (run_dir / "domain_evaluation_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(output_root)


if __name__ == "__main__":
    main()
