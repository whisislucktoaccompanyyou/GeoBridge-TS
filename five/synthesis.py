"""Claim small independent shards using kernel locks. A killed worker releases its shard."""

import fcntl
import time
import numpy as np
import torch
from PIL import Image
from five.common import (
    CFG,
    DATA,
    N,
    PILOT,
    YDIR,
    atomic_json,
    check,
    fingerprint,
    folder,
    progress,
    read,
    rows,
    sha256,
    verify_inputs,
    write_manifest,
)
from five.train import DEVICE, tensor, bridge_model, load_net, build_geometry
from data.paired_pseudo import transform_info, restore_probability, letterbox
from model.segmentation_core import SegmentationCore, InitialGenerator, freeze
from model.ot_bridge.bridge import sample_bridge
from pseudo_labels.quality import save_png

SIZE = 1 if PILOT else 32
SHARDS = range(0, N, SIZE)


def version():
    return fingerprint(
        dict(
            config=CFG,
            data=verify_inputs(),
            weights={
                j: read(folder(j) / "complete.json")["last_sha"]
                for j in ("G0", "Bridge", "E1")
            },
        )
    )


def synthesize(row, ref, seed, models, ver):
    sid = row["sample_id"]
    g0, bridge, teacher = models
    _, p, v = tensor(row)
    x = tensor(ref)[0]
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    with torch.no_grad():
        x0 = g0(p, x, torch.randn(x.shape, device=DEVICE, generator=gen))
    y, energy = sample_bridge(
        bridge,
        x0,
        build_geometry(p),
        p,
        v,
        torch.ones_like(p),
        teacher,
        CFG["bridge"],
        CFG["gpg"],
        gen,
    )
    check(torch.isfinite(y).all(), sid + " 非有限合成图")
    info = transform_info(row["width"], row["height"], 256)
    arr = restore_probability(torch.where(v > 0, y, -torch.ones_like(y)), info)
    img = YDIR / (sid + ".png")
    save_png(img, ((arr + 1) * 127.5).clip(0, 255).round().astype("uint8"))
    preview = YDIR / (sid + ".npy")
    with Image.open(img) as im:
        np.save(preview, np.asarray(letterbox(im, info)))
    return dict(
        row,
        image_path=str(img),
        image_sha256=sha256(img),
        source_sample_id=sid,
        source_sha256=row["image_sha256"],
        reference_sample_id=ref["sample_id"],
        seed=seed,
        generation_version=ver,
        gpg=energy,
        y_canvas=str(preview),
        y_hash=sha256(preview),
    )


def generate():
    ver = version()
    pool = rows(DATA / "pairs.jsonl")
    YDIR.mkdir(parents=True, exist_ok=True)
    models = [
        freeze(load_net(j, k, m))
        for j, k, m in [
            ("G0", "g0", InitialGenerator(CFG)),
            ("Bridge", "bridge", bridge_model()),
            ("E1", "student", SegmentationCore(CFG)),
        ]
    ]
    for start in SHARDS:
        dest = YDIR / f"shard_{start}.jsonl"
        if dest.exists():
            continue
        with (YDIR / f"{start}.lock").open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if dest.exists():
                continue
            records = []
            for row in pool[start : start + SIZE]:
                seed = int(fingerprint([2026, row["sample_id"]])[:15], 16)
                index = seed % len(pool)
                while pool[index]["subject_id"] == row["subject_id"]:
                    index = (index + 1) % len(pool)
                records.append(synthesize(row, pool[index], seed, models, ver))
            write_manifest(dest, records)
            print("shard", start, "done", flush=True)


def lock_y():
    ver = version()
    start = time.monotonic()
    pool = {r["sample_id"]: r for r in rows(DATA / "pairs.jsonl")}
    records = sum([rows(YDIR / f"shard_{i}.jsonl") for i in SHARDS], [])
    check([r["sample_id"] for r in records] == list(pool), "Y 顺序或覆盖异常")
    for i, r in enumerate(records, 1):
        s = r["sample_id"]
        check(
            s == r["source_sample_id"]
            and r["generation_version"] == ver
            and r["subject_id"] != pool[r["reference_sample_id"]]["subject_id"]
            and r["source_sha256"] == pool[s]["image_sha256"]
            and r["pseudo_mask_path"] == pool[s]["pseudo_mask_path"]
            and sha256(r["pseudo_mask_path"])
            == r["pseudo_sha256"]
            == pool[s]["pseudo_sha256"]
            and sha256(r["image_path"]) == r["image_sha256"]
            and sha256(r["y_canvas"]) == r["y_hash"],
            s,
        )
        with Image.open(r["image_path"]) as im:
            check(
                im.size == (pool[s]["width"], pool[s]["height"]) and im.mode == "L", s
            )
        if i % 100 == 0 or i == N:
            progress("lock_Y", i, start)
    dest = YDIR / "manifest.jsonl"
    write_manifest(dest, records)
    atomic_json(
        folder("lock_Y") / "complete.json",
        dict(n=len(records), version=ver, manifest=sha256(dest)),
    )
