#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--watch", type=int, default=0)
    args = parser.parse_args()
    while True:
        root = args.run_dir.resolve()
        plan = read(root / "plan.json")
        jobs = plan.get("jobs", [])
        done = failed = running = 0
        remaining_seconds = 0.0
        lines = []
        for job in jobs:
            folder = root / "jobs" / job["id"]
            status = read(folder / "status.json")
            state = status.get("state", "queued")
            if state == "completed": done += 1
            elif state in ("failed", "interrupted"): failed += 1
            elif state == "running": running += 1
            if state != "completed":
                remaining_seconds += float(job.get("estimate_seconds", 600))
            progress = read(folder / "progress.json")
            if state == "running" and progress:
                step = f"{progress.get('step', 0)}/{progress.get('total', job.get('steps', 0))}"
                lines.append(f"{job['id']} running {step} GPU={status.get('gpu', '?')}")
        total = len(jobs)
        overall = "completed" if total and done == total else "running"
        print(f"总状态: {overall}")
        print(f"任务: {done}/{total} 完成，失败/中断 {failed}，运行中 {running}")
        if overall != "completed":
            print(f"粗略剩余时间: {remaining_seconds / 3600:.1f} 小时")
        print(f"结果目录: {root}")
        for line in lines:
            print(line)
        if not args.watch or overall == "completed":
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
