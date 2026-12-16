import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageEnhance

from configuration import public_config, sha256
from data.fundus_manifest import atomic_json, write_manifest
from scripts import run_student_ablation as entry
from training.checkpoints import model_fingerprint
from training.smoke import smoke_config, make_mock_data
from training.stages import Pipeline


@pytest.fixture
def source_run(base, tmp_path):
    source = tmp_path/'source'
    cfg = smoke_config(base, source)
    cfg['synthesis']['generator'] = 'g0'
    cfg['gpg']['enabled'] = False
    cfg['training']['teacher_initialization'] = 'best'
    cfg['data']['unlabeled_only'] = True
    rows, _ = make_mock_data(cfg, source/'images')
    mask_paths = [r['gt_mask_path'] for r in rows[:2]]
    rows[0].pop('gt_mask_path')
    extra = dict(rows[0], sample_id='mock_extra', subject_id='mock_extra_subject')
    image_path = source/'images/extra.png'
    with Image.open(rows[0]['image_path']) as raw:
        ImageEnhance.Brightness(raw).enhance(.8).save(image_path)
    extra.update(image_path=str(image_path), image_sha256=sha256(image_path))
    rows.append(extra)
    write_manifest(cfg['paths']['input_manifest'], rows)
    accepted = []
    for row, mask in zip(rows[:2], mask_paths):
        transform = source/(row['sample_id']+'.transform.json')
        atomic_json(transform, dict(mock=True))
        accepted.append(dict(row, pseudo_mask_path=mask, pseudo_sha256=sha256(mask),
                             pseudo_status='accepted', pseudo_source='local_import', pseudo_version='fixture',
                             transform_path=str(transform)))
    write_manifest(cfg['paths']['accepted_manifest'], accepted)
    pipeline = Pipeline(cfg)
    pipeline.train('warmup-student')
    pipeline.initialize_teacher()
    pipeline.train('train-g0')
    pipeline.synthesize()
    atomic_json(source/'launch_config.json', public_config(cfg))
    atomic_json(source/'checkpoints/g0_selection.json', dict(step=2, checkpoint=str(source/'checkpoints/g0_last.pt')))
    return source


def arguments(source, output):
    return SimpleNamespace(source_run=source, cache_run=source, run_dir=output, device='cpu',
                           steps=4, validate_every=2, log_every=1, check_only=False)


def test_fair_sampling_disabled_paths_and_resume(source_run, tmp_path, monkeypatch):
    args = arguments(source_run, tmp_path/'interrupted')
    real_update = entry.Reporter.update
    def interrupt(self, phase, **kwargs):
        result = real_update(self, phase, **kwargs)
        if kwargs.get('group') == 'S2' and kwargs.get('step') == 3:
            raise RuntimeError('simulated interruption')
        return result
    monkeypatch.setattr(entry.Reporter, 'update', interrupt)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        entry.run(args)
    monkeypatch.setattr(entry.Reporter, 'update', real_update)
    entry.run(args)
    reference_args = arguments(source_run, tmp_path/'reference')
    entry.run(reference_args)
    logs = {}
    for group in ('S0', 'S1', 'S2'):
        path = args.run_dir/group
        logs[group] = entry.read_rows(path/'training.jsonl')
        assert [r['step'] for r in logs[group]] == [1, 2, 3, 4]
        state = torch.load(path/'student_last.pt', map_location='cpu', weights_only=False)
        reference = torch.load(reference_args.run_dir/group/'student_last.pt', map_location='cpu', weights_only=False)
        assert state['model_fingerprints'] == reference['model_fingerprints']
        assert state['step'] == state['ema_steps'] == 4
    assert [r['a'] for r in logs['S0']] == [r['a'] for r in logs['S1']] == [r['a'] for r in logs['S2']]
    assert [r['c'] for r in logs['S1']] == [r['c'] for r in logs['S2']]
    assert all('c' not in r and 'u' not in r for r in logs['S0'])
    assert all('u' not in r for r in logs['S1'])
    assert logs['S2'][0]['lambda_u'] == 0
    assert logs['S2'][1]['lambda_u'] == .1
    assert json.loads((args.run_dir/'status.json').read_text())['state'] == 'complete'
    assert (args.run_dir/'comparison.csv').exists()
    before = sha256(args.run_dir/'S2/student_last.pt')
    entry.run(args)
    assert sha256(args.run_dir/'S2/student_last.pt') == before
    args.steps += 1
    with pytest.raises(ValueError, match='来源/预算/配置变化'):
        entry.run(args)


def test_step_zero_remains_best(source_run, tmp_path, monkeypatch):
    warmup = torch.load(source_run/'checkpoints/warmup_best.pt', map_location='cpu', weights_only=False)
    initial_hash = warmup['model_fingerprints']['student']
    real_validation = entry.validation_report
    def declining(model, *args):
        result = real_validation(model, *args)
        result['overall']['dice'] = .99 if model_fingerprint(model) == initial_hash else .01
        return result
    monkeypatch.setattr(entry, 'validation_report', declining)
    args = arguments(source_run, tmp_path/'declining')
    entry.run(args)
    result = json.loads((args.run_dir/'result.json').read_text())
    assert all(r['best_step'] == 0 for r in result['groups'])
    for group in ('S0', 'S1', 'S2'):
        best = torch.load(args.run_dir/group/'student_best.pt', map_location='cpu', weights_only=False)
        assert best['step'] == 0
        assert best['model_fingerprints']['student'] == initial_hash


def test_check_only_does_not_create_output_and_corrupt_cache_fails(source_run, tmp_path):
    args = arguments(source_run, tmp_path/'check')
    args.check_only = True
    entry.run(args)
    assert not args.run_dir.exists()
    first = entry.read_rows(source_run/'synthetic/manifest.jsonl')[0]
    Path(first['image_path']).write_bytes(b'corrupted')
    args.check_only = False
    with pytest.raises(ValueError, match='合成图或目标路径/哈希变化'):
        entry.run(args)


def test_amp_overflow_retries_same_input_buffers_rng_and_only_one_update():
    torch.manual_seed(17)
    model = torch.nn.Linear(2, 1)
    model.register_buffer('forward_count', torch.tensor(0))
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    scaler = torch.amp.GradScaler('cpu', init_scale=8., enabled=True)
    original = copy.deepcopy(model)
    samples, events = [], []
    def backward(use_amp):
        model.forward_count.add_(1)
        x = torch.rand(1, 2)
        samples.append(x.clone())
        loss = model(x).square().mean()
        scaler.scale(loss).backward()
        if len(samples) == 1:
            model.weight.grad.fill_(float('inf'))
        return dict(loss_a=float(loss.detach()))
    result = entry.finite_update(model, optimizer, scaler, backward, 1., True, events.append)
    assert result['amp_retries'] == 1 and result['amp_scale'] == 4.
    assert torch.equal(samples[0], samples[1])
    assert model.forward_count.item() == 1
    assert len(events) == 1 and events[0]['nonfinite_parameters'] == ['weight']
    assert all(state['step'].item() == 1 for state in optimizer.state.values())
    # Retrying must match one clean update at the smaller scale.
    reference_optimizer = torch.optim.Adam(original.parameters(), lr=.01)
    reference_loss = original(samples[0]).square().mean()
    reference_loss.backward()
    torch.nn.utils.clip_grad_norm_(original.parameters(), 1.)
    reference_optimizer.step()
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), original.parameters()))


def test_numerical_repair_preserves_identity_but_rejects_scientific_changes(source_run, tmp_path):
    args = arguments(source_run, tmp_path/'repair')
    args.run_dir.mkdir()
    _, launch, _, _ = entry.configure(args)
    old = copy.deepcopy(launch)
    old['implementation']['scripts/run_student_ablation.py'] = 'previous_implementation'
    atomic_json(args.run_dir/'launch.json', old)
    with pytest.raises(ValueError, match='resume-numerical-fix'):
        entry.bind_launch(args.run_dir, launch)
    assert entry.bind_launch(args.run_dir, launch, True) == old
    assert entry.bind_launch(args.run_dir, launch) == old
    assert entry.read_json(args.run_dir/'launch.json') == old
    changed = copy.deepcopy(launch)
    changed['config']['training']['student_lr'] *= .5
    with pytest.raises(ValueError, match='来源/预算/配置变化'):
        entry.bind_launch(args.run_dir, changed, True)


def test_persistent_nonfinite_gradients_never_update_parameters():
    model = torch.nn.Linear(1, 1)
    before = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    scaler = torch.amp.GradScaler('cpu', init_scale=8., enabled=True)
    events = []
    def backward(use_amp):
        loss = model(torch.ones(1, 1)).square().mean()
        scaler.scale(loss).backward()
        model.weight.grad.fill_(float('nan'))
        return dict(loss_a=float(loss.detach()))
    with pytest.raises(RuntimeError, match='重试后梯度仍非有限'):
        entry.finite_update(model, optimizer, scaler, backward, 1., True, events.append)
    assert len(events) == 9 and events[-1]['terminal']
    assert not events[-1]['amp']
    assert not optimizer.state
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())
