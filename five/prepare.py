import time
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
from PIL import Image, ImageOps
from data.local_fundus import drive_rows, kaggle_images
from data.cross_dataset import stare_rows
from data.paired_pseudo import transform_info, letterbox
from five.common import (
    CFG,
    DATA,
    N,
    PILOT,
    PROJECT,
    Path,
    atomic_json,
    check,
    fingerprint,
    rows,
    sha256,
    splits,
    write_manifest,
)


def canvas(row, key):
    sid = row["sample_id"]
    path = DATA / "inputs" / (sid + ".npy")
    for field, h in [
        ("image_path", "image_sha256"),
        (key, "pseudo_sha256" if key == "pseudo_mask_path" else "gt_sha256"),
        ("fov_path", "fov_sha256"),
    ]:
        digest = sha256(row[field])
        check(row.get(h, digest) == digest, "文件变化 " + sid)
        row[h] = digest
    info = transform_info(row["width"], row["height"], 256)
    arrays = []
    for i, field in enumerate(("image_path", key, "fov_path")):
        with Image.open(row[field]) as raw:
            if i:
                check(
                    raw.mode in ("L", "P", "1") and raw.getexif().get(274, 1) == 1, sid
                )
                im = raw.convert("L")
                check(
                    {j for j, n in enumerate(im.histogram()) if n} <= {0, 255},
                    sid + " 非二值",
                )
            else:
                im = ImageOps.exif_transpose(raw).convert("L")
            check(im.size == (row["width"], row["height"]), sid + " 尺寸")
            arrays.append(np.asarray(letterbox(im, info, nearest=bool(i))))
    check(np.count_nonzero(arrays[1] & arrays[2]) > 0, sid + " 无视野内前景")
    np.save(path, np.stack(arrays))
    row["canvas_sha256"] = sha256(path)
    return row


def prepare():
    start = time.time()
    (DATA / "inputs").mkdir(parents=True, exist_ok=True)
    base = PROJECT / "runs/geobridge_ts/kaggle_parts_01_08"
    raw = PROJECT.parent / "data"
    pairs = kaggle_images(
        PROJECT.parent / "kaggle(good)", [f"part_{i:02}" for i in range(1, 9)]
    )
    by_id = {x.stem: (x, p) for x, p in pairs}
    qc = rows(base / "mask_qc.jsonl")
    a = sorted(rows(base / "accepted.jsonl"), key=lambda r: r["sample_id"])
    check(
        len(qc) == len(pairs) == 8000 and {q["sample_id"] for q in qc} == set(by_id),
        "分片变更",
    )
    check(
        {q["sample_id"] for q in qc if q["status"] == "accepted"}
        == {r["sample_id"] for r in a},
        "质检不符",
    )
    check(
        {q["sample_id"] for q in qc if q["status"] == "missing_mask"}
        == {k for k, (_, p) in by_id.items() if not p.exists()},
        "缺失文件变化",
    )
    for r in a:
        sid = r["sample_id"]
        check(
            (Path(r["image_path"]), Path(r["pseudo_mask_path"])) == by_id[sid]
            and not r["mock"]
            and r["subject_id"] == "kaggle_" + sid.split("_")[0]
            and r["split"] == "train",
            sid,
        )
    if PILOT:
        a = a[:N]
    check(len(a) == N and len({r["pseudo_sha256"] for r in a}) == N, "数量或伪标签重复")
    labeled = drive_rows(raw / "DRIVE/training", 2026) + stare_rows(
        raw / "STARE", raw / "labels-ah（stare的人工标注）", DATA
    )
    for r in labeled:
        r.pop("split")
    check(len({r["image_sha256"] for r in a + labeled}) == N + 40, "重复图")
    labels = {r["sample_id"]: canvas(r, "gt_mask_path") for r in labeled}
    atomic_json(DATA / "labels.json", labels)
    atomic_json(DATA / "splits.json", splits(labels))
    write_manifest(
        DATA / "excluded.jsonl", [r for r in qc if r["status"] != "accepted"]
    )
    with ProcessPoolExecutor(8) as pool:
        for i, row in enumerate(
            pool.map(canvas, a, ["pseudo_mask_path"] * N, chunksize=8), 1
        ):
            a[i - 1] = row
            if i % 100 == 0 or i == N:
                print(i, N, round(time.time() - start), flush=True)
                atomic_json(
                    DATA / "progress.json",
                    dict(done=i, total=N, seconds=time.time() - start),
                )
    write_manifest(DATA / "pairs.jsonl", a)
    preview = Image.new("RGB", (4 * 256, 4 * 256))
    for i, row in enumerate(a[:: max(1, N // 16)][:16]):
        x, m, v = np.load(DATA / "inputs" / (row["sample_id"] + ".npy"))
        rgb = np.stack([x, np.maximum(x, m), x], axis=-1)
        preview.paste(Image.fromarray(rgb), (i % 4 * 256, i // 4 * 256))
    preview.save(DATA / "overlay.png")
    atomic_json(
        DATA / "ready.json",
        dict(
            n=N,
            subjects=len({r["subject_id"] for r in a}),
            qc=Counter(r["status"] for r in qc),
            config=fingerprint(CFG),
            pilot=PILOT,
            files={
                k: sha256(DATA / k)
                for k in ("pairs.jsonl", "splits.json", "labels.json", "excluded.jsonl")
            },
        ),
    )


if __name__ == "__main__":
    prepare()
