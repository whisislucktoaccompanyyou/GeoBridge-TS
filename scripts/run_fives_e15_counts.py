#!/usr/bin/env python3
"""Train one E15 FR-UNet pretraining or manual-label branch.

This entry point is used by the multi-count scheduler.  Pseudo-label
pretraining is shared by all manual-label counts.  A zero-label branch keeps
the selected initialization checkpoint and performs no artificial optimizer
updates.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "third_party/FR-UNet"))
from models.fr_unet import FR_UNet


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def tensor(row: dict, key: str, side: int, device: torch.device) -> torch.Tensor:
    with Image.open(row[key]) as raw:
        image = ImageOps.exif_transpose(raw)
        if key == "image_path":
            array = np.asarray(image.convert("L"), np.float32)
            array = (array - float(array.min())) / max(1.0, float(array.max() - array.min()))
            interpolation = Image.Resampling.BILINEAR
        else:
            array = np.asarray(image.convert("L"), np.float32) / 255.0
            interpolation = Image.Resampling.NEAREST
        height, width = array.shape
        scale = min(side / width, side / height)
        new_width, new_height = round(width * scale), round(height * scale)
        canvas = np.zeros((side, side), dtype=np.float32)
        resized = np.asarray(Image.fromarray(array, mode="F").resize((new_width, new_height), interpolation), dtype=np.float32)
        top, left = (side - new_height) // 2, (side - new_width) // 2
        canvas[top : top + new_height, left : left + new_width] = resized
    return torch.from_numpy(canvas[None, None]).to(device)


def loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    probability = logits.sigmoid()
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid).sum() / valid.sum().clamp_min(1)
    dice = 1 - (2 * (probability * target * valid).sum() + 1) / ((probability * valid).sum() + (target * valid).sum() + 1)
    return 0.65 * bce + 0.35 * dice


@torch.inference_mode()
def validate(net: torch.nn.Module, items: list[dict], device: torch.device, side: int) -> float | None:
    net.eval()
    values = []
    for row in items:
        image = tensor(row, "image_path", side, device)
        truth = tensor(row, row["label_key"], side, device)
        valid = tensor(row, "fov_path", side, device) if row.get("fov_path") else torch.ones_like(truth)
        prediction = (net(image).sigmoid() > 0.5) & (valid > 0.5)
        target = (truth > 0.5) & (valid > 0.5)
        denominator = prediction.sum() + target.sum()
        if denominator:
            values.append(float(2 * (prediction & target).sum() / denominator))
    net.train()
    return float(np.mean(values)) if values else None


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load_state(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("pretrain", "finetune"), required=True)
    parser.add_argument("--mode", choices=("A", "B", "C"), required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--pretrain-steps", type=int, default=23103)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(args.prepared.read_text(encoding="utf-8"))
    side = int(cfg["preprocessing"].get("width", 512)) if isinstance(cfg.get("preprocessing"), dict) else 512
    # The prepared manifest records the 512 canvas in transform entries. Keep
    # the explicit default for the generated multi-count manifests.
    side = int(cfg.get("image_size", side))
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    random.seed(2026 + ord(args.mode) + args.count)
    np.random.seed(2026 + ord(args.mode) + args.count)
    torch.manual_seed(2026 + ord(args.mode) + args.count)

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    last = run_dir / "last.pt"
    net = FR_UNet().to(device)

    if args.phase == "pretrain":
        if args.mode == "C":
            source = args.init_checkpoint or PROJECT / "weights/fr_unet/preview_finetuned.pth"
            net.load_state_dict(load_state(source)["state_dict"], strict=True)
        optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-5)
        pseudo = rows(Path(cfg["paths"]["kaggle"]))
        total = args.pretrain_steps
        start = 0
        if args.resume and last.exists():
            state = torch.load(last, map_location="cpu", weights_only=False)
            net.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            start = state["step"]
        began = time.time()
        for step in range(start + 1, total + 1):
            row = pseudo[(step - 1) % len(pseudo)]
            image = tensor(row, "image_path", side, device)
            target = tensor(row, "pseudo_mask_path", side, device)
            valid = torch.ones_like(target)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                value = loss(net(image), target, valid)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            optimizer.step()
            if step % 200 == 0 or step == total:
                print(f"E15-{args.mode}-pretrain {step}/{total} loss={float(value):.5f}", flush=True)
                save_json(run_dir / "progress.json", dict(stage="pretrain", step=step, total=total, elapsed=time.time() - began, updated_at=time.time()))
                torch.save({"model": net.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, last)
        torch.save({"state_dict": net.state_dict(), "mode": args.mode, "step": total, "validation_dice": None}, run_dir / "selected.pth")
        save_json(run_dir / "result.json", dict(mode=args.mode, phase="pretrain", step=total, seconds=time.time() - began))
        return

    if args.init_checkpoint is None:
        raise ValueError("finetune 阶段需要 --init-checkpoint")
    initial = load_state(args.init_checkpoint)
    net.load_state_dict(initial["state_dict"], strict=True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4 if args.mode == "B" else 3e-4, weight_decay=1e-5)
    human = rows(Path(cfg["paths"][f"train_{args.count}"]))
    validation = rows(Path(cfg["paths"]["validation"]))
    if args.count == 0:
        torch.save({"state_dict": net.state_dict(), "mode": args.mode, "step": 0, "validation_dice": validate(net, validation, device, side)}, run_dir / "selected.pth")
        save_json(run_dir / "result.json", dict(mode=args.mode, phase="finetune", count=0, step=0, best_validation_dice=None, seconds=0.0))
        save_json(run_dir / "progress.json", dict(stage="completed", step=0, total=0, elapsed=0.0, updated_at=time.time()))
        print(f"E15-{args.mode}-{args.count} completed without manual updates", flush=True)
        return

    start, best = 0, -1.0
    if args.resume and last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best = state["step"], state["best"]
    began = time.time()
    for step in range(start + 1, args.steps + 1):
        row = human[(step - 1) % len(human)]
        image = tensor(row, "image_path", side, device)
        target = tensor(row, "gt_mask_path", side, device)
        valid = tensor(row, "fov_path", side, device) if row.get("fov_path") else torch.ones_like(target)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            value = loss(net(image), target, valid)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
        optimizer.step()
        if step % 200 == 0 or step == args.steps:
            score = validate(net, validation, device, side)
            if score is not None and score > best:
                best = score
                torch.save({"state_dict": net.state_dict(), "mode": args.mode, "step": step, "validation_dice": score}, run_dir / "selected.pth")
            print(f"E15-{args.mode}-{args.count} {step}/{args.steps} loss={float(value):.5f} val={score}", flush=True)
            save_json(run_dir / "progress.json", dict(stage="finetune", step=step, total=args.steps, elapsed=time.time() - began, updated_at=time.time(), best_validation_dice=best))
            torch.save({"model": net.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "best": best}, last)
    save_json(run_dir / "result.json", dict(mode=args.mode, phase="finetune", count=args.count, step=args.steps, best_validation_dice=best, seconds=time.time() - began))


if __name__ == "__main__":
    main()
