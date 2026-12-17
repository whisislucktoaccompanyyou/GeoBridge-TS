import json
from pathlib import Path

import pytest

from data.fundus_manifest import atomic_json
from scripts import run_method_suite as runner
from scripts import status_method_suite as monitor


def test_failed_job_continues_and_queue_returns_failure(tmp_path, monkeypatch):
    calls = []
    def train(cfg, *args):
        calls.append(cfg['method'])
        if cfg['method'] == 'manual_baseline':
            raise ValueError('bad data')
    monkeypatch.setattr(runner, 'run_one', train)
    cfg = dict(mock=True, paths=dict(output_dir=str(tmp_path)))
    tasks = [('manual_baseline', 'drive_to_stare', 2026), ('patch_unet', 'drive_to_stare', 2026)]
    with pytest.raises(RuntimeError, match='1 项失败'):
        runner._worker(tasks, 'cpu', cfg, ({'drive_to_stare': []}, {'manual': []}, []),
                       False, dict(keep_going=True))
    assert calls == ['manual_baseline', 'patch_unet']
    a = tmp_path / 'manual_baseline/drive_to_stare/seed_2026'
    b = tmp_path / 'patch_unet/drive_to_stare/seed_2026'
    assert json.loads((a/'task_status.json').read_text())['state'] == 'failed'
    assert 'bad data' in (a/'error.txt').read_text()
    assert json.loads((b/'task_status.json').read_text())['state'] == 'completed'


def test_eta_uses_longest_gpu_queue_and_never_claims_failed_run_complete(tmp_path, monkeypatch):
    now = 1800000000
    monkeypatch.setattr(monitor.time, 'time', lambda: now)
    monkeypatch.setattr(monitor, 'alive', lambda pid: True)
    plan = dict(started_at=now-100, state='running', mock=False, pid=12,
                config=dict(training=dict(epochs=1, steps_per_epoch=100), model=dict(e1_weights='')),
                queues=[dict(device=f'cuda:{i}', tasks=[['manual_baseline', d, 2026]])
                        for i, d in enumerate(('drive_to_stare', 'stare_to_drive'))])
    atomic_json(tmp_path/'suite_status.json', plan)
    for q in plan['queues']:
        method, direction, seed = q['tasks'][0]
        folder = tmp_path / method / direction / f'seed_{seed}'
        atomic_json(folder/'task_status.json', dict(state='running', pid=12))
        atomic_json(folder/'progress_supervised.json', dict(phase='supervised', step=50,
                    total=100, initial_step=0, elapsed=100, updated_at=now))
    # Each queue needs 100 training seconds + 30 overhead: max=130, not sum=260.
    expected = monitor.datetime.fromtimestamp(now+130, monitor.TZ).strftime('%Y-%m-%d %H:%M:%S')
    text = monitor.inspect(tmp_path)
    assert f'预计队列结束：{expected}' in text
    assert '0/2 完成' in text and '100/200 (50.0%)' in text
    plan['state'] = 'failed'
    atomic_json(tmp_path/'suite_status.json', plan)
    assert '预计队列结束' not in monitor.inspect(tmp_path)


def test_results_exported_even_when_launch_fails(tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError('worker crashed')
    monkeypatch.setattr(runner, 'launch', fail)
    with pytest.raises(RuntimeError, match='worker crashed'):
        runner.main(['--smoke', '--methods', 'manual_baseline', '--output-dir', str(tmp_path)])
    root = tmp_path/'smoke'
    assert not (root/'method_suite_results.xlsx').exists()
    assert (root/'README.md').is_file()
    assert '尚无已完成' in (root/'README.md').read_text(encoding='utf-8')
    assert json.loads((root/'suite_status.json').read_text())['state'] == 'failed'
