#!/usr/bin/env python3
"""Rebuild the CSV and Excel summaries without training or running inference."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pseudo_labels.jobs import RunLock
from training.suite_reports import summarize
from training.suite_workbook import export_results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path, help='包含各方法目录的结果根目录')
    args = parser.parse_args(argv)
    root = args.run_dir.expanduser().resolve()
    if not root.is_dir():
        parser.error(f'找不到结果目录 {root}')
    with RunLock(root / '.suite.lock'):
        rows = summarize(root)
        output = export_results(root, rows)
    print(f'{len(rows)} 个已完成任务，结果表 {output}')


if __name__ == '__main__':
    main()
