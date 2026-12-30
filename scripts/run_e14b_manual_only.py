#!/usr/bin/env python3
"""Run the E14-B pure-manual baseline at all count levels.

The model starts from random initialization, uses only FIVES manual masks, and
keeps E14-B's fixed BatchNorm-statistics training rule.  No Kaggle mask is
read by a training branch.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from configuration import fingerprint
from data.fundus_manifest import atomic_json, write_manifest
from data.fives_four_methods import load_config, prepare
from pseudo_labels.jobs import RunLock

COUNTS = (0, 4, 8, 16, 32, 64, 580)
STEPS = 8000


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write(path: Path, value: dict) -> None:
    atomic_json(path, value)


def prepare_local(root: Path) -> tuple[Path, Path]:
    source_prepared = PROJECT / "runs/fives_e10_e15_20261223_counts_0_4_8_16_32_580/data_512/data/prepared.json"
    old = read(source_prepared)
    if not old:
        raise FileNotFoundError(source_prepared)
    pool = [json.loads(line) for line in Path(old["paths"]["training_pool"]).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = dict(old["paths"])
    for count in COUNTS:
        manifest = data_dir / f"train_{count}.jsonl"
        write_manifest(manifest, pool[:count])
        paths[f"train_{count}"] = str(manifest)
    prepared_path = data_dir / "prepared.json"
    prepared = dict(old, paths=paths, image_size=512, manual_only=True)
    atomic_json(prepared_path, prepared)
    cfg = load_config(PROJECT / "config/fives_e10_e15_512.json")
    cfg["counts"] = list(COUNTS)
    cfg["output_dir"] = str(root.resolve())
    cfg["manual_only"] = True
    cfg_path = root / "config.json"
    atomic_json(cfg_path, cfg)
    return cfg_path, prepared_path


def torch_save(path: Path, value: dict) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def zero_branch(root: Path, job: dict, cfg: dict, prepared: dict) -> None:
    import torch
    from training.fives_four_methods import build_model
    from training.checkpoints import seed_everything
    folder = root / "jobs" / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["seed"])
    model = build_model(cfg, False)
    torch_save(folder / "selected.pt", dict(model=model.state_dict(), step=0, global_step=0,
                                             val_dice=None, data_hash=prepared["data_hash"], job_hash=fingerprint(job)))
    write(folder / "progress.json", dict(stage="completed", step=0, total=0, elapsed=0.0, updated_at=time.time()))
    write(folder / "training_result.json", dict(job=job, selected_step=0, selected_val_dice=None,
                                                data_hash=prepared["data_hash"], manual_only=True, finished_at=time.time()))


def worker(root: Path, job_id: str) -> None:
    import torch
    from training.fives_four_methods import run_evaluation, run_training
    plan = read(root / "plan.json")
    job = next(item for item in plan["jobs"] if item["id"] == job_id)
    cfg = read(root / "config.json")
    prepared = read(root / "data" / "prepared.json")
    device = "cuda:0" if os.environ.get("E14B_MANUAL_GPU", "cpu") != "cpu" else "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_device(0)
    if job["kind"] == "zero":
        zero_branch(root, job, cfg, prepared)
    elif job["kind"] == "finetune":
        run_training(cfg, prepared, job, root, device, resume=True)
    else:
        run_evaluation(cfg, prepared, job, root, device)


def gpu_available(gpu: str) -> bool:
    try:
        out = subprocess.check_output(["nvidia-smi", f"--id={gpu}", "--query-gpu=utilization.gpu,memory.free",
                                       "--format=csv,noheader,nounits"], text=True, timeout=5).strip()
        util, free = (int(x.strip()) for x in out.split(",", 1))
        return util < 90 and free >= 12000
    except (OSError, subprocess.SubprocessError, ValueError):
        return False


def make_plan() -> list[dict]:
    jobs = []
    for count in COUNTS:
        family = "E14-B-manual"
        job_id = f"E14-B-manual_{count}"
        jobs.append(dict(id=job_id, kind="zero" if count == 0 else "finetune", family=family,
                         method=family, variant="fixed_bn", count=count, steps=STEPS, deps=[],
                         manual_only=True, estimate_seconds=5 if count == 0 else 700))
    for count in COUNTS:
        source = f"E14-B-manual_{count}"
        jobs.append(dict(id=f"evaluate_{source}", kind="evaluate", family="E14-B-manual",
                         method="E14-B-manual", variant="fixed_bn", count=count, steps=420,
                         deps=[source], source=source, estimate_seconds=230))
    return jobs


def schedule(root: Path, jobs: list[dict], gpus: list[str], resume: bool) -> None:
    write(root / "plan.json", dict(jobs=jobs, gpus=gpus, started_at=time.time()))
    states = {}
    for job in jobs:
        folder = root / "jobs" / job["id"]
        folder.mkdir(parents=True, exist_ok=True)
        old = read(folder / "status.json")
        artifact = folder / ("evaluation_result.json" if job["kind"] == "evaluate" else "training_result.json")
        if resume and old.get("state") == "completed" and artifact.is_file():
            states[job["id"]] = old
        else:
            states[job["id"]] = dict(state="queued", updated_at=time.time())
            write(folder / "status.json", states[job["id"]])
    active = {}
    stopping = False

    def stop(signum, _frame):
        nonlocal stopping
        stopping = True
        for child, *_ in active.values():
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while True:
        for gpu, (child, job, stream, began) in list(active.items()):
            code = child.poll()
            if code is None:
                continue
            stream.close()
            folder = root / "jobs" / job["id"]
            artifact = folder / ("evaluation_result.json" if job["kind"] == "evaluate" else "training_result.json")
            ok = code == 0 and artifact.is_file()
            states[job["id"]] = dict(states[job["id"]], state="completed" if ok else ("interrupted" if stopping else "failed"),
                                     exit_code=code, elapsed=time.time() - began, finished_at=time.time())
            write(folder / "status.json", states[job["id"]])
            print(f"{job['id']}: {states[job['id']]['state']}", flush=True)
            del active[gpu]
        if stopping and not active:
            raise KeyboardInterrupt("已停止，可用 --resume 恢复")
        for gpu in gpus:
            if gpu in active or (gpu != "cpu" and not gpu_available(gpu)):
                continue
            ready = next((job for job in jobs if states[job["id"]]["state"] == "queued" and
                          all(states[dep]["state"] == "completed" for dep in job["deps"])), None)
            if ready is None:
                continue
            folder = root / "jobs" / ready["id"]
            env = dict(os.environ, E14B_MANUAL_GPU=str(gpu), CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
            stream = (folder / "console.log").open("a", encoding="utf-8", buffering=1)
            child = subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker", ready["id"],
                                      "--run-dir", str(root)], cwd=PROJECT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            began = time.time()
            states[ready["id"]] = dict(state="running", pid=child.pid, gpu=gpu, started_at=began)
            write(folder / "status.json", states[ready["id"]])
            active[gpu] = (child, ready, stream, began)
            print(f"GPU {gpu} -> {ready['id']}", flush=True)
        if not active and not any(s["state"] == "queued" for s in states.values()):
            break
        time.sleep(2)
    write(root / "server_status.json", dict(state="completed", finished_at=time.time()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=PROJECT / "runs/e14b_manual_only_20261224")
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--foreground", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    if args.worker:
        worker(root, args.worker)
        return
    if not args.foreground:
        root.mkdir(parents=True, exist_ok=True)
        with (root / "server.log").open("a", encoding="utf-8") as stream:
            child = subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--foreground", *sys.argv[1:]],
                                     cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     start_new_session=True)
        print(f"已后台启动 PID={child.pid}\n结果目录 {root}\n进度 bash scripts/status_e14b_manual_only.sh {root} --watch 30")
        return
    root.mkdir(parents=True, exist_ok=True)
    with RunLock(root / ".run.lock"):
        cfg_path, prepared_path = prepare_local(root)
        # Copy the prepared manifest into the fixed location used by workers.
        prepared_path.parent.mkdir(parents=True, exist_ok=True)
        jobs = make_plan()
        write(root / "server_status.json", dict(state="running", started_at=time.time(), gpus=args.gpus.split(","), total_jobs=len(jobs)))
        schedule(root, jobs, args.gpus.split(","), args.resume)


if __name__ == "__main__":
    main()
