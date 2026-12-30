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
        plan = read(root / "e15_domain_eval_plan.json")
        jobs = plan.get("jobs", [])
        done = failed = running = 0
        lines = []
        for job in jobs:
            folder = Path(job["run_dir"])
            state = read(folder / "domain_eval_status.json").get("state", "queued")
            if state == "completed": done += 1
            elif state == "failed": failed += 1
            elif state == "running":
                running += 1
                lines.append(f"{job['id']} running GPU={read(folder / 'domain_eval_status.json').get('gpu', '?')}")
        total = len(jobs)
        overall = "completed" if total and done == total else "running"
        print(f"总状态: {overall}")
        print(f"任务: {done}/{total} 完成，失败 {failed}，运行中 {running}")
        print("当前批次没有 E15 的 64 张检查点，64 张保持空缺")
        print(f"结果目录: {root}")
        for line in lines:
            print(line)
        if not args.watch or overall == "completed":
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
