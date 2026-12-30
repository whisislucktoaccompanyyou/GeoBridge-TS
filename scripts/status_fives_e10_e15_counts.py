#!/usr/bin/env python3
"""Show count-batch progress and an ETA without attaching to training jobs."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def inspect(root: Path) -> str:
    root = root.resolve()
    plan = read(root / "plan.json")
    jobs = plan.get("jobs", [])
    states = {job["id"]: read(root / "jobs" / job["id"] / "status.json") for job in jobs}
    done = sum(state.get("state") == "completed" for state in states.values())
    failed = [job["id"] for job in jobs if states[job["id"]].get("state") in ("failed", "blocked", "interrupted")]
    running = [job for job in jobs if states[job["id"]].get("state") == "running"]
    expected = sum(float(job.get("estimate_seconds", 0)) for job in jobs)
    finished_expected = sum(float(job.get("estimate_seconds", 0)) for job in jobs if states[job["id"]].get("state") == "completed")
    remaining = max(0.0, expected - finished_expected)
    # The scheduler can use one or two cards depending on current utilization.
    usable = max(1, len(plan.get("gpus", [])))
    if running:
        usable = max(1, len(running))
    eta = datetime.fromtimestamp(time.time() + remaining / usable).strftime("%Y-%m-%d %H:%M:%S")
    server = read(root / "server_status.json")
    lines = [
        f"结果目录: {root}",
        f"总状态: {server.get('state', 'preparing')}",
        f"任务: {done}/{len(jobs)} 完成，失败/中断 {len(failed)}",
        f"预计完成: {eta}（约剩 {remaining / usable / 3600:.1f} 小时，按当前可用 GPU 粗略估计）",
    ]
    for job in jobs:
        state = states[job["id"]]
        if state.get("state") in ("running", "failed", "interrupted"):
            progress = read(root / "jobs" / job["id"] / "progress.json")
            lines.append(f"{job['id']:<22} {state.get('state', 'queued'):<11} "
                         f"{progress.get('step', 0)}/{progress.get('total', job.get('steps', 0))} "
                         f"GPU={state.get('gpu', '-')} "
                         f"{progress.get('stage', '')}")
    if failed:
        lines.append("失败任务日志: " + ", ".join(f"jobs/{job}/error.txt" for job in failed))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--watch", type=float)
    args = parser.parse_args()
    while True:
        if args.watch:
            print("\033[2J\033[H", end="")
        print(inspect(args.run_dir), flush=True)
        if not args.watch:
            return
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
