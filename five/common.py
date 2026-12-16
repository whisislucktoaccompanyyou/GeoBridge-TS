"""Paths, split definitions and the immutable five-experiment protocol."""

import json
import os
from pathlib import Path
from configuration import sha256, fingerprint
from data.fundus_manifest import atomic_json, write_manifest as write_manifest

PROJECT = Path.cwd()
ROOT = Path(os.environ.get("FIVE_ROOT", PROJECT / "runs/five_experiments")).resolve()
DATA = ROOT / "shared_data"
YDIR = ROOT / "generator" / "Y"
OUT = ROOT / "results"
CFG = json.loads((PROJECT / "config/five.json").read_text())
PILOT = ROOT.name == "pilot"
if PILOT:
    CFG["training"].update(
        student_steps=4,
        g0_steps=2,
        bridge_steps=2,
        warmup_steps=2,
        checkpoint_every=2,
        validate_every=2,
    )
N = CFG["training"]["student_steps"]
JOINT = [f"E3_fold{i}" for i in range(5)] + ["E4", "E5"]
STUDENTS = ["E1", "E2"] + JOINT
WARM = ["warm_" + x for x in JOINT]
JOBS = (
    ["G0", "E1", "Bridge"]
    + WARM
    + ["generate", "lock_Y", "E2"]
    + JOINT
    + ["evaluate", "export"]
)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def folder(job):
    if job in ("G0", "Bridge", "generate", "lock_Y"):
        return ROOT / "generator" / job
    if job in ("evaluate", "export"):
        return ROOT / job
    ex, _, fold = job.removeprefix("warm_").partition("_")
    return (
        ROOT
        / ex
        / "seed_2026"
        / (fold or "single")
        / ("warmup" if job.startswith("warm_") else "train")
    )


def splits(labeled):
    import numpy as np

    blocks = {}
    for domain in ("drive", "stare"):
        ids = sorted(k for k in labeled if k.startswith(domain + "_"))
        check(
            len(ids) == 20 and len({labeled[k]["subject_id"] for k in ids}) == 20,
            "需按受试者重新分组",
        )
        blocks[domain] = (
            np.random.default_rng(2026).permutation(ids).reshape(5, 4).tolist()
        )
    full = {d: sum(b, []) for d, b in blocks.items()}
    result = {}
    for name in STUDENTS:
        train, val, test = [], [], []
        for d, b in blocks.items():
            if name.startswith("E3"):
                k = int(name[-1])
                test += b[k]
                val += b[(k + 1) % 5]
                train += sum(
                    [v for i, v in enumerate(b) if i not in (k, (k + 1) % 5)], []
                )
            elif (name, d) in [("E4", "drive"), ("E5", "stare")]:
                val += b[0]
                train += sum(b[1:], [])
            else:
                test += full[d]
        check(
            len(set(train + val + test)) == len(train + val + test) == 40,
            name + " 划分交叉",
        )
        result[name] = dict(train=train, val=val, test=test)
    check(
        sorted(sum([result[x]["test"] for x in JOINT[:5]], [])) == sorted(labeled),
        "折外覆盖错误",
    )
    return result


def budget(job):
    t = CFG["training"]
    if job in WARM:
        return t["warmup_steps"]
    return dict(G0=t["g0_steps"], Bridge=t["bridge_steps"], evaluate=160, export=1).get(
        job, N
    )


def verify_inputs():
    ready = read(DATA / "ready.json")
    check(
        ready["config"] == fingerprint(CFG) and ready["pilot"] == PILOT,
        "数据和参数不匹配",
    )
    for key, digest in ready["files"].items():
        check(sha256(DATA / key) == digest, key + " 变化")
    return fingerprint(ready)


def progress(job, done, start, offset=0, **details):
    import time

    atomic_json(
        folder(job) / "progress.json",
        dict(
            done=done,
            total=budget(job),
            time=time.time(),
            rate=(done - offset) / max(time.monotonic() - start, 1e-6),
            **details,
        ),
    )
