#!/usr/bin/env python3
"""Show E6-E8 progress and an updated Beijing-time completion estimate."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import statistics
import time
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Shanghai")


def read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def stamp(value):
    return datetime.fromtimestamp(value, TZ).strftime("%Y-%m-%d %H:%M:%S")


def human(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}小时{seconds % 3600 // 60:02d}分"


def remaining(job, state, progress, rates):
    total = int(job.get("steps", 0))
    done = int(progress.get("step", 0)) if state.get("state") == "running" else 0
    left = max(0, total - done)
    kind = job.get("kind", "")
    rate = rates.get(kind, {"pretrain": .10, "finetune": .12,
                            "control": .12, "evaluate": 2.0}.get(kind, .12))
    return left * rate


def estimate(jobs, states, progresses, slots_count):
    rates = {}
    for job in jobs:
        state = states[job["id"]]
        steps = int(job.get("steps", 0))
        elapsed = float(state.get("elapsed", 0) or 0)
        progress = progresses[job["id"]]
        if state.get("state") == "running":
            steps = int(progress.get("step", 0)) - int(progress.get("initial_step", 0))
            elapsed = float(progress.get("elapsed", elapsed) or elapsed)
        if state.get("state") == "completed" and steps > 0 and elapsed > 0:
            rates.setdefault(job.get("kind", ""), []).append(elapsed / steps)
        elif state.get("state") == "running" and steps > 0 and elapsed > 0:
            rates.setdefault(job.get("kind", ""), []).append(elapsed / steps)
    rates = {kind: statistics.median(values) for kind, values in rates.items()}
    slots = [0.0] * max(1, slots_count)
    finish = {}
    for job in jobs:
        state = states[job["id"]].get("state")
        if state in ("completed", "failed", "blocked", "interrupted"):
            finish[job["id"]] = 0.0
        elif state == "running":
            slot = min(range(len(slots)), key=lambda i: slots[i])
            left = remaining(job, states[job["id"]], progresses[job["id"]], rates)
            slots[slot] = left
            finish[job["id"]] = left
    waiting = [j for j in jobs if states[j["id"]].get("state") == "queued"]
    while waiting:
        ready = [j for j in waiting if all(dep in finish for dep in j.get("deps", []))]
        if not ready:
            return None, rates
        job = min(ready, key=lambda j: max(
            min(slots), max((finish[d] for d in j.get("deps", [])), default=0)))
        slot = min(range(len(slots)), key=lambda i: slots[i])
        start = max(slots[slot], max((finish[d] for d in job.get("deps", [])), default=0))
        finish[job["id"]] = start + remaining(job, states[job["id"]], progresses[job["id"]], rates)
        slots[slot] = finish[job["id"]]
        waiting.remove(job)
    return max(slots, default=0), rates


def inspect(root):
    now = time.time()
    server = read(root / "server_status.json")
    plan = read(root / "plan.json")
    jobs = plan.get("jobs", [])
    print(f"北京时间 {stamp(now)}")
    print(f"结果目录 {root}")
    if not server:
        print("状态 尚未生成 server_status.json")
        return
    state = server.get("state", "unknown")
    if state in ("preparing", "running") and not alive(server.get("pid")):
        state = "interrupted"
    print(f"状态 {state}，GPU {','.join(plan.get('gpus', server.get('gpus', []))) or '待定'}")
    if not jobs:
        prep = read(root / "prepare_progress.json")
        if prep:
            step, total = prep.get("step", 0), prep.get("total", 0)
            print(f"数据准备 {prep.get('stage', '准备中')} {step}/{total}")
            if step and total > step and prep.get("elapsed", 0):
                prep_left = (float(prep["elapsed"]) / step) * (total - step)
                print(f"预计数据准备结束 {stamp(now + prep_left)}，剩余约 {human(prep_left)}")
        rough = read(root / "launcher_meta.json").get("rough_finish_at")
        print(f"预计全部结束 {stamp(rough) if rough else '准备完成后计算'}（粗估）")
        return
    states = {j["id"]: read(root / "jobs" / j["id"] / "status.json") or {"state": "queued"}
              for j in jobs}
    progresses = {j["id"]: read(root / "jobs" / j["id"] / "progress.json") for j in jobs}
    done = sum(states[j["id"]].get("state") == "completed" for j in jobs)
    failed = [j["id"] for j in jobs if states[j["id"]].get("state") in ("failed", "blocked", "interrupted")]
    train = [j for j in jobs if j.get("kind") != "evaluate"]
    evals = [j for j in jobs if j.get("kind") == "evaluate"]
    print(f"任务完成 {done}/{len(jobs)}，训练 {sum(states[j['id']].get('state') == 'completed' for j in train)}/{len(train)}，评估 {sum(states[j['id']].get('state') == 'completed' for j in evals)}/{len(evals)}")
    if failed:
        print("失败或受阻 " + ", ".join(failed))
    if state == "running" and not failed:
        eta, rates = estimate(jobs, states, progresses, len(plan.get("gpus", server.get("gpus", ["0", "1"]))))
        if eta is not None:
            rough = not rates or any(k not in rates for k in ("pretrain", "finetune", "evaluate"))
            print(f"预计全部结束 {stamp(now + eta)}，剩余约 {human(eta)}（{'粗估' if rough else '按实测速度外推'}）")
    for job in jobs:
        s = states[job["id"]]
        if s.get("state") == "running":
            p = progresses[job["id"]]
            print(f"GPU {s.get('gpu', '?')} {job['id']} {p.get('stage', job.get('kind'))} {p.get('step', 0)}/{job.get('steps', 0)}")
    if state == "completed" and server.get("finished_at"):
        print(f"实际结束时间 {stamp(server['finished_at'])}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1] / "runs/fives_e6_e8_20261221_initial")
    parser.add_argument("--watch", type=float)
    args = parser.parse_args()
    while True:
        if args.watch:
            print("\033[2J\033[H", end="")
        inspect(args.run_dir.resolve())
        if not args.watch:
            return
        time.sleep(max(1, args.watch))


if __name__ == "__main__":
    main()
