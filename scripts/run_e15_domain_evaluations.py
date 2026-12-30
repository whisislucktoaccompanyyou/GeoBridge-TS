#!/usr/bin/env python3
"""Evaluate completed E15 checkpoints on FIVES, DRIVE and STARE-AH."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
COUNTS = (0, 4, 8, 16, 32, 580)
MODES = "ABC"


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def make_jobs(root: Path) -> list[dict]:
    jobs = []
    for mode in MODES:
        for count in COUNTS:
            run = root / "jobs" / f"E15-{mode}_{count}"
            jobs.append(dict(id=f"E15-{mode}_{count}", mode=mode, count=count, run_dir=str(run),
                             steps=420, estimate_seconds=180))
    return jobs


def run_scheduler(root: Path, gpus: list[str], resume: bool) -> None:
    prepared = root / "data_512/data/prepared.json"
    script = PROJECT / "scripts/evaluate_e15_domains.py"
    jobs = make_jobs(root)
    plan = dict(jobs=jobs, gpus=gpus, started_at=time.time(), counts=list(COUNTS),
                note="E15 当前批次没有 64 张检查点，因此 64 张留空")
    write(root / "e15_domain_eval_plan.json", plan)
    states = {}
    for job in jobs:
        folder = Path(job["run_dir"])
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / "domain_evaluation_result.json"
        old = read(folder / "domain_eval_status.json")
        if resume and output.is_file():
            states[job["id"]] = dict(state="completed", updated_at=time.time())
            write(folder / "domain_eval_status.json", states[job["id"]])
        else:
            states[job["id"]] = dict(state="queued", updated_at=time.time())
            write(folder / "domain_eval_status.json", states[job["id"]])
    active = {}
    while True:
        for gpu, (child, job, stream, began) in list(active.items()):
            code = child.poll()
            if code is None:
                continue
            stream.close()
            folder = Path(job["run_dir"])
            ok = code == 0 and (folder / "domain_evaluation_result.json").is_file()
            states[job["id"]] = dict(state="completed" if ok else "failed", exit_code=code,
                                     elapsed=time.time() - began, finished_at=time.time())
            write(folder / "domain_eval_status.json", states[job["id"]])
            print(f"{job['id']}: {states[job['id']]['state']}", flush=True)
            del active[gpu]
        for gpu in gpus:
            if gpu in active:
                continue
            ready = next((job for job in jobs if states[job["id"]]["state"] == "queued"), None)
            if ready is None:
                continue
            folder = Path(ready["run_dir"])
            stream = (folder / "domain_eval_console.log").open("a", encoding="utf-8", buffering=1)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
            command = [sys.executable, "-u", str(script), "--mode", ready["mode"],
                       "--prepared", str(prepared), "--run-dir", str(folder),
                       "--device", "cuda:0", "--batch-size", "8"]
            child = subprocess.Popen(command, cwd=PROJECT, env=env, stdout=stream,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            began = time.time()
            states[ready["id"]] = dict(state="running", pid=child.pid, gpu=gpu, started_at=began)
            write(folder / "domain_eval_status.json", states[ready["id"]])
            active[gpu] = (child, ready, stream, began)
            print(f"GPU {gpu} -> {ready['id']}", flush=True)
        if not active and not any(value["state"] == "queued" for value in states.values()):
            break
        time.sleep(2)
    write(root / "e15_domain_eval_status.json", dict(state="completed", finished_at=time.time(),
                                                       total=len(jobs)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=PROJECT / "runs/fives_e10_e15_20261223_counts_0_4_8_16_32_580")
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--foreground", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    if not args.foreground:
        root.mkdir(parents=True, exist_ok=True)
        with (root / "e15_domain_eval_server.log").open("a", encoding="utf-8") as stream:
            child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--foreground",
                                      *sys.argv[1:]], cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        print(f"已后台启动 PID={child.pid}")
        print(f"进度 bash scripts/status_e15_domain_evaluations.sh {root} --watch 30")
        return
    run_scheduler(root, args.gpus.split(","), args.resume)


if __name__ == "__main__":
    main()
