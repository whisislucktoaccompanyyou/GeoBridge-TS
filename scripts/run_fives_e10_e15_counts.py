#!/usr/bin/env python3
"""Schedule E10--E15 across the requested manual-label counts.

The original first-round runner is intentionally left unchanged.  This batch
uses a separate result directory and shares pseudo-label pretraining within a
resolution and method family.  Counts are 0, 4, 8, 16, 32 and 580 by default.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from configuration import fingerprint
from data.fundus_manifest import atomic_json, write_manifest
from data.fives_four_methods import load_config, prepare
from training.fives_four_methods import base_weights
from pseudo_labels.jobs import RunLock


COUNTS = (0, 4, 8, 16, 32, 580)
PRETRAIN_STEPS = 3 * 7701
FINETUNE_STEPS = 8000


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write(path: Path, value: dict) -> None:
    atomic_json(path, value)


def estimate(kind: str, size: int, mode: str = "") -> int:
    if kind == "zero":
        return 5
    if kind == "e15_pretrain":
        return 13000
    if kind == "e15_finetune":
        return 4200 if mode == "B" else 5200
    if kind == "pretrain":
        return {512: 1300, 768: 5600, 1024: 10500}[size]
    if kind == "finetune":
        return {512: 700, 768: 1250, 1024: 2400}[size]
    if kind == "evaluate":
        return {512: 230, 768: 260, 1024: 320}[size]
    return 600


def make_config(source: Path, output_dir: Path, counts: tuple[int, ...], probability: bool = False) -> tuple[dict, Path]:
    cfg = load_config(source)
    cfg["counts"] = list(counts)
    cfg["output_dir"] = str(output_dir.resolve())
    if probability:
        cfg["probability_root"] = str((PROJECT.parent / "kaggle(good)" / "FR_UNet_probabilities").resolve())
    output_dir.mkdir(parents=True, exist_ok=True)
    return cfg, output_dir


def add_training(jobs: list[dict], job_id: str, *, family: str, method: str, variant: str,
                 count: int | None, steps: int, deps: list[str], cfg_path: Path,
                 prepared_path: Path, size: int, kind: str = "finetune") -> None:
    jobs.append(dict(id=job_id, kind=kind, family=family, method=method, variant=variant,
                     count=count, steps=steps, deps=deps, cfg_path=str(cfg_path),
                     prepared_path=str(prepared_path), image_size=size,
                     estimate_seconds=estimate(kind, size)))


def make_plan(root: Path, prepared: dict[str, dict], configs: dict[str, Path], counts: tuple[int, ...]) -> list[dict]:
    jobs: list[dict] = []
    p512, p768, p1024 = (Path(prepared[k]["paths"]["prepared_json"]) for k in ("512", "768", "1024"))
    # The prepared JSON paths above are added by prepare_batch below.
    jobs.append(dict(id="E10_pretrain", kind="pretrain_structure", family="E10", method="E10",
                     variant="standard", count=None, steps=PRETRAIN_STEPS, deps=[],
                     cfg_path=str(configs["512"]), prepared_path=str(p512), image_size=512,
                     keep_structure_head=True, estimate_seconds=estimate("pretrain", 512)))
    jobs.append(dict(id="E11-A_pretrain", kind="pretrain_structure", family="E11-A", method="E11-A",
                     variant="standard", count=None, steps=PRETRAIN_STEPS, deps=[],
                     cfg_path=str(configs["768"]), prepared_path=str(p768), image_size=768,
                     keep_structure_head=True, estimate_seconds=estimate("pretrain", 768)))
    jobs.append(dict(id="E11-B_pretrain", kind="pretrain_structure", family="E11-B", method="E11-B",
                     variant="standard", count=None, steps=PRETRAIN_STEPS, deps=[],
                     cfg_path=str(configs["1024"]), prepared_path=str(p1024), image_size=1024,
                     keep_structure_head=True, estimate_seconds=estimate("pretrain", 1024)))
    jobs.append(dict(id="E13-A_pretrain", kind="pretrain_confidence_weighted", family="E13-A", method="E13-A",
                     variant="confidence_weighted", count=None, steps=PRETRAIN_STEPS,
                     deps=["E10_pretrain"], cfg_path=str(configs["512"]), prepared_path=str(p512), image_size=512,
                     estimate_seconds=estimate("pretrain", 512)))
    jobs.append(dict(id="E13-B_pretrain", kind="pretrain_soft_probability", family="E13-B", method="E13-B",
                     variant="soft_probability", count=None, steps=PRETRAIN_STEPS,
                     deps=["E10_pretrain"], cfg_path=str(configs["512"]), prepared_path=str(p512), image_size=512,
                     estimate_seconds=estimate("pretrain", 512)))

    common_512 = [
        ("E10", "standard", "E10_pretrain"),
        ("E12-A", "cldice", "E10_pretrain"),
        ("E12-B", "structure_finetune", "E10_pretrain"),
        ("E12-C", "error_weighted", "E10_pretrain"),
        ("E14-A", "progressive", "E10_pretrain"),
        ("E14-B", "fixed_bn", "E10_pretrain"),
        ("E14-C", "mixed", "E10_pretrain"),
    ]
    for count in counts:
        for family, variant, dep in common_512:
            add_training(jobs, f"{family}_{count}", family=family, method=family, variant=variant,
                         count=count, steps=FINETUNE_STEPS, deps=[dep], cfg_path=configs["512"],
                         prepared_path=p512, size=512, kind="finetune" if count else "zero")
        for family, dep, size in (("E11-A", "E11-A_pretrain", 768), ("E11-B", "E11-B_pretrain", 1024)):
            add_training(jobs, f"{family}_{count}", family=family, method=family, variant="standard",
                         count=count, steps=FINETUNE_STEPS, deps=[dep], cfg_path=configs[str(size)],
                         prepared_path={768: p768, 1024: p1024}[size], size=size,
                         kind="finetune" if count else "zero")
        for family, variant, dep in (("E13-A", "confidence_weighted", "E13-A_pretrain"),
                                     ("E13-B", "soft_probability", "E13-B_pretrain")):
            add_training(jobs, f"{family}_{count}", family=family, method=family, variant=variant,
                         count=count, steps=FINETUNE_STEPS, deps=[dep], cfg_path=configs["512"],
                         prepared_path=p512, size=512, kind="finetune" if count else "zero")

    # FR-UNet pretraining is shared across counts. B starts from the supplied
    # external checkpoint and therefore has no separate pretraining job.
    jobs.append(dict(id="E15-A_pretrain", kind="e15_pretrain", family="E15-A", method="E15-A",
                     variant="A", count=None, steps=23103, deps=[], cfg_path=str(configs["512"]),
                     prepared_path=str(p512), image_size=512, estimate_seconds=estimate("e15_pretrain", 512, "A")))
    jobs.append(dict(id="E15-C_pretrain", kind="e15_pretrain", family="E15-C", method="E15-C",
                     variant="C", count=None, steps=23103, deps=[], cfg_path=str(configs["512"]),
                     prepared_path=str(p512), image_size=512, estimate_seconds=estimate("e15_pretrain", 512, "C")))
    preview = str((PROJECT / "weights/fr_unet/preview_finetuned.pth").resolve())
    for count in counts:
        for mode, dep in (("A", "E15-A_pretrain"), ("B", None), ("C", "E15-C_pretrain")):
            job_id = f"E15-{mode}_{count}"
            jobs.append(dict(id=job_id, kind="e15_finetune", family=f"E15-{mode}", method=f"E15-{mode}",
                             variant=mode, count=count, steps=FINETUNE_STEPS, deps=[dep] if dep else [],
                             cfg_path=str(configs["512"]), prepared_path=str(p512), image_size=512,
                             init_checkpoint=preview if mode == "B" else None,
                             estimate_seconds=estimate("e15_finetune", 512, mode)))

    # E10--E14 evaluation is intentionally after all training jobs. It uses the
    # existing native-coordinate evaluator and does not consume test labels for selection.
    training = [job for job in jobs if job["kind"] in ("finetune", "zero")]
    for source in training:
        jobs.append(dict(id=f"evaluate_{source['id']}", kind="evaluate", family=source["family"],
                         method=source["method"], variant=source["variant"], count=source["count"],
                         steps=420, deps=[source["id"]], source=source["id"], cfg_path=source["cfg_path"],
                         prepared_path=source["prepared_path"], image_size=source["image_size"],
                         estimate_seconds=estimate("evaluate", source["image_size"])))
    return jobs


def prepare_batch(root: Path, counts: tuple[int, ...]) -> tuple[dict[str, dict], dict[str, Path]]:
    # Reuse the already audited and cached native data from the completed
    # 64-label runs. Only the nested manual manifests are regenerated here.
    # This avoids decoding 7,701 Kaggle images three more times at startup.
    data: dict[str, dict] = {}
    configs: dict[str, Path] = {}
    existing = {
        "512": PROJECT / "runs/fives_e13_20261223_all_new/data/prepared.json",
        "768": PROJECT / "runs/fives_e11_A_20261222_all_new/data/prepared.json",
        "1024": PROJECT / "runs/fives_e11_B_20261222_all_new/data/prepared.json",
    }
    sources = {"512": PROJECT / "config/fives_e10_e15_512.json",
               "768": PROJECT / "config/fives_e11_A.json",
               "1024": PROJECT / "config/fives_e11_B.json"}
    for size, source in sources.items():
        cfg, _ = make_config(source, root / f"data_{size}", counts, probability=(size == "512"))
        config_path = root / "configs" / f"config_{size}.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        old = read(existing[size])
        old_pool = Path(old["paths"]["training_pool"])
        pool = [json.loads(line) for line in old_pool.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        data_dir = root / f"data_{size}" / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        paths = dict(old["paths"])
        for count in counts:
            manifest = data_dir / f"train_{count}.jsonl"
            write_manifest(manifest, pool[:count])
            paths[f"train_{count}"] = str(manifest)
        prepared_path = data_dir / "prepared.json"
        prepared = dict(old, paths=paths, image_size=int(size), reused_cached_data=True)
        atomic_json(prepared_path, prepared)
        paths["prepared_json"] = str(prepared_path)
        prepared["paths"] = paths
        data[size] = prepared
        configs[size] = config_path
    return data, configs


def zero_branch(root: Path, job: dict, prepared: dict, cfg: dict) -> None:
    folder = root / "jobs" / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    source = root / "jobs" / job["deps"][0] / "selected.pt"
    state = torch_load(source)
    model_state = state["model"]
    if job["variant"] != "structure_finetune":
        model_state = base_weights(model_state)
    selected = dict(model=model_state, step=0, global_step=0, val_dice=None,
                    data_hash=prepared["data_hash"], job=job)
    torch_save(folder / "selected.pt", selected)
    write(folder / "progress.json", dict(stage="completed", step=0, total=0, elapsed=0.0, updated_at=time.time()))
    write(folder / "training_result.json", dict(job=job, initialization=job["deps"][0],
                                                selected_step=0, selected_val_dice=None,
                                                data_hash=prepared["data_hash"], finished_at=time.time()))


def torch_load(path: Path) -> dict:
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def torch_save(path: Path, value: dict) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def worker(root: Path, job_id: str) -> None:
    import torch
    from training.fives_four_methods import run_evaluation, run_training
    plan = read(root / "plan.json")
    job = next(item for item in plan["jobs"] if item["id"] == job_id)
    cfg = read(Path(job["cfg_path"]))
    prepared = read(Path(job["prepared_path"]))
    device = "cuda:0" if os.environ.get("FIVES_COUNTS_GPU", "cpu") != "cpu" else "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_device(0)
    if job["kind"] == "zero":
        zero_branch(root, job, prepared, cfg)
        return
    if job["kind"] == "finetune" or job["kind"].startswith("pretrain_"):
        run_training(cfg, prepared, job, root, device, resume=True)
        return
    if job["kind"] == "evaluate":
        run_evaluation(cfg, prepared, job, root, device)
        return
    script = PROJECT / "scripts/run_fives_e15_counts.py"
    command = [sys.executable, "-B", "-u", str(script), "--phase",
               "pretrain" if job["kind"] == "e15_pretrain" else "finetune",
               "--mode", job["variant"], "--prepared", job["prepared_path"],
               "--run-dir", str(root / "jobs" / job["id"]), "--device", device,
               "--count", str(job["count"] if job["count"] is not None else 0)]
    if job["kind"] == "e15_pretrain":
        command += ["--pretrain-steps", str(job["steps"])]
        if job["variant"] == "C":
            command += ["--init-checkpoint", str((PROJECT / "weights/fr_unet/preview_finetuned.pth").resolve())]
    else:
        command += ["--steps", str(job["steps"])]
        source = root / "jobs" / job["deps"][0] / "selected.pth" if job["deps"] else Path(job["init_checkpoint"])
        command += ["--init-checkpoint", str(source)]
    subprocess.run(command, cwd=PROJECT, check=True)


def gpu_available(gpu: str) -> bool:
    try:
        output = subprocess.check_output(["nvidia-smi", f"--id={gpu}", "--query-gpu=utilization.gpu,memory.free",
                                          "--format=csv,noheader,nounits"], text=True, timeout=5).strip()
        util, free = (int(value.strip()) for value in output.split(",", 1))
        return util < 90 and free >= 12000
    except (OSError, subprocess.SubprocessError, ValueError):
        return False


def job_priority(job: dict) -> tuple[int, int]:
    """Run the requested groups in the order E10, E11, E14, then the rest."""
    family = str(job.get("family", ""))
    if family == "E10":
        return (0, 0)
    if family in {"E11-A", "E11-B"}:
        return (1, 0)
    if family.startswith("E14"):
        return (2, 0)
    if job.get("kind") == "evaluate" and (family.startswith("E12") or family.startswith("E13")):
        return (3, 0)
    if family.startswith("E15"):
        return (4, 0)
    return (3, 0)


def job_phase(job: dict) -> int:
    family = str(job.get("family", ""))
    if family == "E10":
        return 0
    if family in {"E11-A", "E11-B"}:
        return 1
    if family.startswith("E14"):
        return 2
    return 3


def phase_ready(job: dict, jobs: list[dict], states: dict[str, dict]) -> bool:
    phase = job_phase(job)
    return all(states[other["id"]].get("state") == "completed"
               for other in jobs if job_phase(other) < phase)


def schedule(root: Path, jobs: list[dict], gpus: list[str], resume: bool) -> None:
    write(root / "plan.json", dict(jobs=jobs, gpus=gpus, started_at=time.time()))
    states = {}
    for job in jobs:
        folder = root / "jobs" / job["id"]
        folder.mkdir(parents=True, exist_ok=True)
        old = read(folder / "status.json")
        artifact = folder / ("evaluation_result.json" if job["kind"] == "evaluate" else
                             "training_result.json" if job["kind"] in ("finetune", "zero") or job["kind"].startswith("pretrain_") else
                             "result.json")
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
            artifact = folder / ("evaluation_result.json" if job["kind"] == "evaluate" else
                                 "training_result.json" if job["kind"] in ("finetune", "zero") or job["kind"].startswith("pretrain_") else
                                 "result.json")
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
            ready_jobs = [job for job in jobs if states[job["id"]]["state"] == "queued" and
                          all(states[dep]["state"] == "completed" for dep in job["deps"])]
            ready = min(ready_jobs, key=lambda job: (job_priority(job), jobs.index(job))) if ready_jobs else None
            if ready is None:
                continue
            folder = root / "jobs" / ready["id"]
            env = dict(os.environ, FIVES_COUNTS_GPU=str(gpu), CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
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
        if not active and any(value["state"] == "queued" for value in states.values()):
            time.sleep(10)
            continue
        time.sleep(2)
    write(root / "server_status.json", dict(state="completed", finished_at=time.time()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=PROJECT / "runs/fives_e10_e15_20261223_counts_0_4_8_16_32_580")
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--counts", default=','.join(map(str, COUNTS)))
    parser.add_argument("--foreground", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--worker")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    if args.worker:
        worker(root, args.worker)
        return
    counts = tuple(int(x) for x in args.counts.split(",") if x.strip())
    if counts != tuple(sorted(set(counts))) or any(count < 0 for count in counts):
        raise ValueError("counts 必须是升序且不重复的非负整数")
    if not args.foreground:
        root.mkdir(parents=True, exist_ok=True)
        with (root / "server.log").open("a", encoding="utf-8") as stream:
            child = subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--foreground", *sys.argv[1:]],
                                     cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     start_new_session=True)
        print(f"已后台启动 PID={child.pid}\n结果目录 {root}\n进度 bash scripts/status_fives_e10_e15_counts.sh {root} --watch 60")
        return
    root.mkdir(parents=True, exist_ok=True)
    with RunLock(root / ".run.lock"):
        write(root / "server_status.json", dict(state="preparing", started_at=time.time(), gpus=args.gpus.split(","), counts=counts))
        prepared, configs = prepare_batch(root, counts)
        if args.check_only:
            write(root / "server_status.json", dict(state="checked", finished_at=time.time()))
            print(json.dumps({key: value["counts"] for key, value in prepared.items()}, ensure_ascii=False, indent=2))
            return
        jobs = make_plan(root, prepared, configs, counts)
        write(root / "server_status.json", dict(state="running", started_at=time.time(), gpus=args.gpus.split(","), counts=counts,
                                                total_jobs=len(jobs)))
        schedule(root, jobs, args.gpus.split(","), args.resume)


if __name__ == "__main__":
    main()
