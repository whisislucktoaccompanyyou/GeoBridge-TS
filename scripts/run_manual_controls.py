#!/usr/bin/env python3
"""Run matched manual-only controls for E14-B and the full pipeline.

The first control starts from the completed E10 pseudo-pretraining checkpoint
and removes pseudo-label loss during the E14-B fine-tuning stage.  The second
control uses only human-labelled FIVES images from random initialization for a
matched pretraining stage and a manual-only fine-tuning stage.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from configuration import fingerprint, sha256
from data.fundus_manifest import atomic_json, write_manifest
from data.fives_four_methods import load_config
from data.suite_transforms import structure_targets
from pseudo_labels.jobs import RunLock

COUNTS = (0, 4, 8, 16, 32, 64, 580)
PRETRAIN_STEPS = 23103
FINETUNE_STEPS = 8000
BASE_PREPARED = PROJECT / "runs/fives_e13_20261223_all_new/data/prepared.json"
BASE_CONFIG = PROJECT / "config/fives_e10_e15_512.json"
E10_CHECKPOINT = PROJECT / "runs/fives_e10_e15_20261223_counts_0_4_8_16_32_580/jobs/E10_pretrain/selected.pt"


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write(path: Path, value: dict) -> None:
    atomic_json(path, value)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def add_structure_cache(rows: list[dict], root: Path, cfg: dict) -> list[dict]:
    """Add the same structure targets used by E10 to manual images."""
    from data.suite_transforms import structure_targets
    cache_root = root / "manual_structure_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    result = []
    for row in rows:
        item = dict(row)
        destination = cache_root / f"{item['sample_id']}.npz"
        if not destination.is_file():
            with Image.open(item["cached_mask"]) as raw:
                mask = np.asarray(raw.convert("L"), dtype=np.float32) / 255.0
            with Image.open(item["cached_fov"]) as raw:
                valid = np.asarray(raw.convert("L"), dtype=np.float32) / 255.0
            target, weight = structure_targets(
                __import__("torch").from_numpy(mask[None]),
                __import__("torch").from_numpy(valid[None]),
                cfg["structure_min_pixels"], cfg["structure_distance_radius"])
            np.savez_compressed(destination, target=target.numpy(), weight=weight.numpy())
        item["cached_structure"] = str(destination)
        item["structure_sha256"] = sha256(destination)
        result.append(item)
    return result


def make_prepared_files(root: Path, cfg: dict) -> dict[str, dict[str, Path]]:
    base = read(BASE_PREPARED)
    if not base:
        raise FileNotFoundError(BASE_PREPARED)
    base_pool = read_jsonl(Path(base["paths"]["training_pool"]))
    prepared_root = root / "prepared"
    prepared_root.mkdir(parents=True, exist_ok=True)
    empty = prepared_root / "empty.jsonl"
    write_manifest(empty, [])
    prepared: dict[str, dict[str, Path]] = {}
    for count in COUNTS:
        rows = base_pool[:count]
        train_path = prepared_root / f"train_{count}.jsonl"
        write_manifest(train_path, rows)
        structure_rows = add_structure_cache(rows, root, cfg) if count else []
        pretrain_kaggle = prepared_root / f"pretrain_manual_{count}.jsonl"
        write_manifest(pretrain_kaggle, structure_rows)
        pretrain = dict(base)
        pretrain["paths"] = dict(base["paths"], **{
            "train_" + str(count): str(train_path),
            "kaggle": str(pretrain_kaggle),
        })
        pretrain_path = prepared_root / f"prepared_manual_pretrain_{count}.json"
        atomic_json(pretrain_path, pretrain)
        finetune = dict(base)
        finetune["paths"] = dict(base["paths"], **{
            "train_" + str(count): str(train_path),
            "kaggle": str(empty),
        })
        finetune_path = prepared_root / f"prepared_manual_finetune_{count}.json"
        atomic_json(finetune_path, finetune)
        prepared[str(count)] = {"pretrain": pretrain_path, "finetune": finetune_path}
    return prepared


def torch_save(path: Path, value: dict) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def zero_random(root: Path, job: dict, cfg: dict, prepared: dict) -> None:
    import torch
    from training.fives_four_methods import build_model
    from training.checkpoints import seed_everything
    folder = root / "jobs" / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["seed"])
    model = build_model(cfg, bool(job.get("structure_model")))
    state = dict(model=model.state_dict(), step=0, global_step=0, val_dice=None,
                 data_hash=prepared["data_hash"], job_hash=fingerprint(job))
    torch_save(folder / "selected.pt", state)
    write(folder / "progress.json", dict(stage="completed", step=0, total=0, elapsed=0.0, updated_at=time.time()))
    write(folder / "training_result.json", dict(job=job, initialization="random", selected_step=0,
                                                selected_val_dice=None, data_hash=prepared["data_hash"],
                                                finished_at=time.time()))


def zero_from_checkpoint(root: Path, job: dict, prepared: dict, source: Path) -> None:
    folder = root / "jobs" / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, folder / "selected.pt")
    import torch
    state = torch.load(folder / "selected.pt", map_location="cpu", weights_only=True)
    write(folder / "progress.json", dict(stage="completed", step=0, total=0, elapsed=0.0, updated_at=time.time()))
    write(folder / "training_result.json", dict(job=job, initialization="E10_pretrain", selected_step=state.get("step", 0),
                                                selected_val_dice=state.get("val_dice"), data_hash=prepared["data_hash"],
                                                finished_at=time.time()))


def worker(root: Path, job_id: str) -> None:
    import torch
    from training.fives_four_methods import run_evaluation, run_training
    plan = read(root / "plan.json")
    job = next(item for item in plan["jobs"] if item["id"] == job_id)
    cfg = read(Path(job["cfg_path"]))
    prepared = read(Path(job["prepared_path"]))
    device = "cuda:0" if os.environ.get("MANUAL_CONTROLS_GPU", "cpu") != "cpu" else "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_device(0)
    if job["kind"] == "zero_random":
        zero_random(root, job, cfg, prepared)
    elif job["kind"] == "zero_e10":
        zero_from_checkpoint(root, job, prepared, E10_CHECKPOINT)
    elif job["kind"] in ("pretrain_structure", "finetune"):
        run_training(cfg, prepared, job, root, device, resume=True)
    elif job["kind"] == "evaluate":
        run_evaluation(cfg, prepared, job, root, device)


def gpu_available(gpu: str) -> bool:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu}", "--query-gpu=utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5).strip()
        util, free = (int(value.strip()) for value in output.split(",", 1))
        return util < 90 and free >= 12000
    except (OSError, subprocess.SubprocessError, ValueError):
        return False


def make_jobs(root: Path, prepared: dict[str, dict[str, Path]], cfg_path: Path) -> list[dict]:
    jobs: list[dict] = [dict(id="E10_pretrain", kind="external", family="E10", method="E10",
                             variant="standard", count=None, steps=23103, deps=[], cfg_path=str(cfg_path),
                             prepared_path=str(prepared["580"]["pretrain"]), estimate_seconds=0)]
    # Direct E14-B fine-tuning ablation is scheduled first.
    for count in COUNTS:
        identifier = f"E14B_manual_ft_{count}"
        jobs.append(dict(id=identifier, kind="zero_e10" if count == 0 else "finetune",
                         family="E14B_manual_ft", method="E14B_manual_ft", variant="fixed_bn",
                         count=count, steps=FINETUNE_STEPS, deps=["E10_pretrain"],
                         manual_only=True, cfg_path=str(cfg_path),
                         prepared_path=str(prepared[str(count)]["finetune"]), estimate_seconds=700))
    # Complete manual-only control from random initialization.
    for count in COUNTS:
        identifier = f"manual_pretrain_{count}"
        jobs.append(dict(id=identifier, kind="zero_random" if count == 0 else "pretrain_structure",
                         family="manual_full_pretrain", method="manual_full", variant="manual_only",
                         count=count, steps=PRETRAIN_STEPS, deps=[], structure_model=True,
                         manual_only=True, cfg_path=str(cfg_path),
                         prepared_path=str(prepared[str(count)]["pretrain"]), estimate_seconds=1400))
    for count in COUNTS:
        identifier = f"manual_full_{count}"
        jobs.append(dict(id=identifier, kind="finetune" if count else "zero_random",
                         family="manual_full_finetune", method="manual_full", variant="fixed_bn",
                         count=count, steps=FINETUNE_STEPS, deps=[f"manual_pretrain_{count}"],
                         manual_only=True, cfg_path=str(cfg_path),
                         prepared_path=str(prepared[str(count)]["finetune"]), estimate_seconds=700,
                         structure_model=False))
    training = [j for j in jobs if j["kind"] in ("zero_random", "zero_e10", "finetune")]
    for source in training:
        if source["id"] == "manual_pretrain_0":
            continue
        jobs.append(dict(id=f"evaluate_{source['id']}", kind="evaluate", family=source["family"],
                         method=source["method"], variant=source["variant"], count=source["count"], steps=420,
                         deps=[source["id"]], source=source["id"], cfg_path=source["cfg_path"],
                         prepared_path=source["prepared_path"], estimate_seconds=230))
    return jobs


def job_priority(job: dict, jobs: list[dict]) -> tuple[int, int]:
    family = job.get("family", "")
    if family == "E14B_manual_ft":
        return (0, jobs.index(job))
    if family == "manual_full_pretrain":
        return (1, jobs.index(job))
    if family == "manual_full_finetune":
        return (2, jobs.index(job))
    return (3, jobs.index(job))


def artifact_for(job: dict, folder: Path) -> Path:
    return folder / ("evaluation_result.json" if job["kind"] == "evaluate" else "training_result.json")


def schedule(root: Path, jobs: list[dict], gpus: list[str], resume: bool) -> None:
    write(root / "plan.json", dict(jobs=jobs, gpus=gpus, started_at=time.time()))
    states = {}
    for job in jobs:
        folder = root / "jobs" / job["id"]
        folder.mkdir(parents=True, exist_ok=True)
        old = read(folder / "status.json")
        if job["kind"] == "external":
            states[job["id"]] = dict(state="completed", updated_at=time.time())
        elif resume and old.get("state") == "completed" and artifact_for(job, folder).is_file():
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
            ok = code == 0 and artifact_for(job, folder).is_file()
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
            ready_jobs = [job for job in jobs if states[job["id"]]["state"] == "queued" and
                          all(states[dep]["state"] == "completed" for dep in job["deps"])]
            if not ready_jobs:
                continue
            ready = min(ready_jobs, key=lambda job: job_priority(job, jobs))
            folder = root / "jobs" / ready["id"]
            env = dict(os.environ, MANUAL_CONTROLS_GPU=str(gpu), CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
            stream = (folder / "console.log").open("a", encoding="utf-8", buffering=1)
            child = subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker", ready["id"],
                                     "--run-dir", str(root)], cwd=PROJECT, env=env, stdin=subprocess.DEVNULL,
                                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            began = time.time()
            states[ready["id"]] = dict(state="running", pid=child.pid, gpu=gpu, started_at=began)
            write(folder / "status.json", states[ready["id"]])
            active[gpu] = (child, ready, stream, began)
            print(f"GPU {gpu} -> {ready['id']}", flush=True)
        if not active and not any(value["state"] == "queued" for value in states.values()):
            break
        time.sleep(2)
    write(root / "server_status.json", dict(state="completed", finished_at=time.time()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=PROJECT / "runs/manual_controls_20261224")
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
        print(f"已后台启动 PID={child.pid}\n结果目录 {root}\n进度 bash scripts/status_manual_controls.sh {root} --watch 60")
        return
    root.mkdir(parents=True, exist_ok=True)
    with RunLock(root / ".run.lock"):
        cfg = load_config(BASE_CONFIG)
        cfg["counts"] = list(COUNTS)
        cfg["output_dir"] = str(root.resolve())
        cfg["manual_only_controls"] = True
        cfg_path = root / "config.json"
        atomic_json(cfg_path, cfg)
        if not E10_CHECKPOINT.is_file():
            raise FileNotFoundError(E10_CHECKPOINT)
        e10_folder = root / "jobs" / "E10_pretrain"
        e10_folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(E10_CHECKPOINT, e10_folder / "selected.pt")
        write(e10_folder / "status.json", dict(state="completed", updated_at=time.time()))
        write(e10_folder / "training_result.json", dict(id="E10_pretrain", state="completed"))
        prepared = make_prepared_files(root, cfg)
        jobs = make_jobs(root, prepared, cfg_path)
        write(root / "server_status.json", dict(state="running", started_at=time.time(), gpus=args.gpus.split(","),
                                                total_jobs=len(jobs)))
        schedule(root, jobs, args.gpus.split(","), args.resume)


if __name__ == "__main__":
    main()
