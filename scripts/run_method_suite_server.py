#!/usr/bin/env python3
"""Detach the existing suite runner and retain logs, lock and exit code."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
for name, value in [('OMP_NUM_THREADS', '2'), ('MKL_NUM_THREADS', '2'),
                    ('OPENBLAS_NUM_THREADS', '1')]:
    os.environ.setdefault(name, value)
from data.fundus_manifest import atomic_json
from pseudo_labels.jobs import RunLock
from scripts.run_method_suite import configuration, parse_args


def main():
    wrapper = argparse.ArgumentParser(add_help=False)
    wrapper.add_argument('--foreground', action='store_true')
    control, rest = wrapper.parse_known_args()
    # User options occur last so they can override server defaults.
    defaults = ['--mode', 'multi_gpu', '--gpus', os.getenv('GEOBRIDGE_GPUS', '0,1'),
                '--output-dir', os.getenv('GEOBRIDGE_RUN_DIR', str(PROJECT / 'runs/method_suite_20261216')),
                '--keep-going']
    args = parse_args(defaults + rest)
    cfg = configuration(args)
    root = Path(cfg['paths']['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    if not control.foreground:
        # The daemon obtains the same lock again; racing starts cannot write together.
        with RunLock(root / '.server.lock'):
            pass
        environment = dict(os.environ)
        for name, value in [('OMP_NUM_THREADS', '2'), ('MKL_NUM_THREADS', '2'),
                            ('OPENBLAS_NUM_THREADS', '1')]:
            environment.setdefault(name, value)
        with (root / 'server.log').open('a', encoding='utf-8') as stream:
            child = subprocess.Popen([sys.executable, '-B', '-u', str(Path(__file__).resolve()),
                                      '--foreground', *rest], cwd=PROJECT, env=environment,
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        time.sleep(1)
        if child.poll() is not None and child.returncode:
            raise SystemExit(f'启动失败，见 {root / "server.log"}')
        print(f'后台启动 PID={child.pid}\n输出目录：{root}\n日志：{root / "server.log"}')
        print(f'进度：bash scripts/status_method_suite.sh "{root}"')
        return
    with RunLock(root / '.server.lock'):
        record = dict(state='running', pid=os.getpid(), started_at=time.time(),
                      command=[sys.executable, '-B', '-u', str(PROJECT / 'scripts/run_method_suite.py'),
                               *defaults, *rest])
        atomic_json(root / 'server_status.json', record)
        child = subprocess.Popen(record['command'], cwd=PROJECT, start_new_session=True)
        record['runner_pid'] = child.pid
        atomic_json(root / 'server_status.json', record)

        def stop(signum, _frame):
            os.killpg(child.pid, signum)

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        code = child.wait()
        record.update(state='completed' if code == 0 else 'failed', exit_code=code,
                      finished_at=time.time())
        atomic_json(root / 'server_status.json', record)
        raise SystemExit(code if code >= 0 else 128-code)


if __name__ == '__main__':
    main()
