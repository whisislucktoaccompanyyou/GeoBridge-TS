import csv
import json
import random
from itertools import product
from pathlib import Path

import pytest
import torch

from data.suite_transforms import apply_style, channel_gamma, structure_targets
from model.method_suite import build_method_model
from scripts.run_method_suite import configuration, main, parse_args, prepare, queues
from training import method_suite as engine
from training.checkpoints import same_training_state, seed_everything
from training.suite_evaluation import METRICS
from training.suite_reports import summarize


def args_for(tmp_path, *args):
    return ['--smoke', '--output-dir', str(tmp_path), '--directions', 'drive_to_stare', *args]


def test_queues_preserve_exact_tasks_and_require_explicit_distinct_gpus():
    args = parse_args(['--methods', 'all', '--directions', 'both', '--seeds', '1', '2026',
                       '--mode', 'multi_gpu', '--gpus', '1,3,4'])
    groups = queues(args)
    assert [name for name, _ in groups] == ['cuda:1', 'cuda:3', 'cuda:4']
    assigned = [job for _, group in groups for job in group]
    assert sorted(assigned) == sorted(product(engine.METHODS, engine.DIRECTIONS, [1, 2026]))
    for gpus in [[], ['--gpus', '1'], ['--gpus', '0,0']]:
        with pytest.raises(SystemExit):
            parse_args(['--mode', 'multi_gpu', *gpus])
    assert len(queues(parse_args(['--smoke']))) == 1


def test_summary_does_not_mix_weights_or_threshold_ties(tmp_path):
    for name, weights, score in [('manual_baseline', None, .6),
                                 ('wnet_no_gamma', 'old', .68), ('wnet_gamma', 'new', .7)]:
        root = tmp_path / name / 'drive_to_stare/seed_2026/test'
        root.mkdir(parents=True)
        result = dict(method=name, matched_input=weights, equal_image_mean=dict(dice=score),
                      control=engine.METHODS[name].control, direction='drive_to_stare',
                      seed=2026, mock=True, comparison_id='fixed', test_label_hashes={},
                      threshold=.5, total_samples=20, student_step=2, source_val_dice=.7,
                      dice_over_070=score > .7, defined_samples=dict(dice=20))
        (root/'summary.json').write_text(json.dumps(result), encoding='utf-8')
    row = next(r for r in summarize(tmp_path) if r['method'] == 'wnet_gamma')
    assert row['delta_control'] is None and row['delta_matched_manual'] is None
    assert row['delta_manual'] == pytest.approx(.1) and not row['dice_over_070']


def test_appearance_changes_no_geometry_and_gamma_is_independent():
    x = torch.full((3, 8, 8), .5)
    valid = torch.ones(1, 8, 8)
    valid[:, :2] = 0
    original = valid.clone()
    changed = apply_style(x, valid, dict(mean=[.1, .5, .9], std=[.1]*3), .7)
    assert changed[0, 4, 4] < .5 < changed[2, 4, 4]
    assert torch.equal(changed[:, :2], x[:, :2]) and torch.equal(original, valid)
    gamma = channel_gamma(x, random.Random(1234), [.7, 1.5])
    assert len(torch.unique(gamma[:, 0, 0])) == 3
    assert torch.equal(gamma, channel_gamma(x, random.Random(1234), [.7, 1.5]))


def test_structure_filter_and_auxiliary_gradient_isolation():
    y = torch.zeros(1, 32, 32)
    y[0, 5:25, 10:13] = 1
    y[0, 2, 2] = 1
    valid = torch.ones_like(y)
    valid[:, -3:] = 0
    target, reliable = structure_targets(y, valid, 8, 8.)
    assert target.shape == (2, 32, 32) and target[0].sum() > 10
    assert target[1].max() == .25
    assert reliable[0, 2, 2] == 0 and reliable[0, 10, 11] > reliable[0, 10, 10]
    assert not reliable[:, -3:].any()
    train = dict(structure_min_pixels=8, structure_distance_radius=8.,
                 structure_loss_weight=.2, pseudo_loss_weight=.5)
    for name, kind in [('dual_head', 'separate'), ('structure_aux', 'structure')]:
        model = build_method_model(name, base_channels=2, depth=2)
        output = model(torch.rand(1, 3, 32, 32))
        engine.auxiliary_loss(output, dict(mask=y, valid=valid), kind, train).backward()
        head = model.human_head if kind == 'separate' else model.head
        aux = model.pseudo_head if kind == 'separate' else model.structure_head
        assert head.weight.grad is None
        assert aux.weight.grad is not None and aux.weight.grad.abs().sum() > 0


def test_weight_load_is_explicit_and_e1_checks_provenance(tmp_path):
    args = args_for(tmp_path, '--methods', 'wnet_gamma', '--wnet-weights', str(tmp_path/'missing.pt'))
    with pytest.raises(FileNotFoundError):
        main(args)
    report = json.loads((tmp_path/'smoke/weights_check.json').read_text(encoding='utf-8'))
    assert report['wnet_gamma']['status'] == 'error'
    cfg = configuration(parse_args(args))
    model = build_method_model('pseudo_pretrain', **engine.model_options(cfg))
    wnet = build_method_model('wnet_gamma', **engine.model_options(cfg))
    path = tmp_path/'weights.pt'
    cfg['model']['wnet_pretrained_weights'] = str(path)
    torch.save(wnet.state_dict(), path)
    assert engine.initialize_weights(wnet, cfg, 'wnet_gamma', [])['status'] == 'loaded'
    torch.save(dict(model=wnet.state_dict(), job_hash='reverse_direction'), path)
    with pytest.raises(ValueError, match='人工监督'):
        engine.initialize_weights(wnet, cfg, 'wnet_gamma', [])
    cfg['model']['e1_weights'] = str(path)
    meta = engine.e1_metadata(cfg, [])
    for key, value in [('input_channels', 1), ('input_size', 256), ('architecture', 'legacy'),
                       ('pool_sha256', 'other'), ('mock', False)]:
        torch.save(dict(model=model.state_dict(), metadata={**meta, key: value}), path)
        with pytest.raises(ValueError, match='E1'):
            engine.initialize_weights(model, cfg, 'pseudo_pretrain', [])
    torch.save(dict(model=model.state_dict(), metadata=meta), path)
    assert engine.initialize_weights(model, cfg, 'pseudo_pretrain', [])['strict']


@pytest.mark.parametrize('phase,method', [('supervised', 'dual_head'), ('denoise', 'ssl_pretrain')])
def test_interrupted_training_replays_sampler_optimizer_and_rng(tmp_path, phase, method):
    args = parse_args(args_for(tmp_path, '--methods', method))
    cfg = dict(configuration(args), method=method, direction='drive_to_stare', seed=2026)
    rows, pools, _ = prepare(args, cfg, Path(cfg['paths']['output_dir']))
    source = [r for r in rows['drive_to_stare'] if r['split'] == 'train']
    val = [r for r in rows['drive_to_stare'] if r['split'] == 'val']
    spec = engine.METHODS[method]
    last = tmp_path / (phase+'_last.pt')
    def execute(resume):
        seed_everything(2026)
        opts = engine.model_options(cfg)
        model = (engine.RGBUNet(out_channels=3, **opts) if phase == 'denoise'
                 else build_method_model(method, **opts))
        engine.train_phase(model, phase, cfg, spec, 'cpu', tmp_path, 'checked',
                           source=source, validation=val, pool=pools[spec.pool], resume=resume)
        return torch.load(last, weights_only=False)

    # Capture the real midway state and replay without changing the configured budget.
    cfg['training']['steps_per_epoch'] = 3
    snapshots = []
    save = engine.save_state
    def capture(path, state):
        save(path, state)
        if path == last and state['step'] == 1:
            snapshots.append(path.read_bytes())
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(engine, 'save_state', capture)
        expected = execute(False)
    last.write_bytes(snapshots[0])
    resumed = execute(True)
    assert same_training_state(expected, resumed)


def test_pretraining_and_finetuning_are_separate_and_only_test_once(tmp_path, monkeypatch):
    samples, tests = [], []
    original_sample, evaluate = engine.sample, engine.test_student
    def record(row, *args, **kwargs):
        samples.append((row.get('domain'), kwargs.get('label_key')))
        return original_sample(row, *args, **kwargs)
    def final(model, target, *args):
        tests.append([r['domain'] for r in target])
        return evaluate(model, target, *args)
    monkeypatch.setattr(engine, 'sample', record)
    monkeypatch.setattr(engine, 'test_student', final)
    args = args_for(tmp_path, '--methods', 'pseudo_pretrain', 'ssl_pretrain', 'manual_baseline')
    main(args)
    supervised = [('drive', 'gt_mask_path')]*2
    assert samples == [(None, 'pseudo_mask_path')]*4 + supervised + [(None, None)]*4 + supervised*2
    root = tmp_path/'smoke'
    for name in ('pseudo_pretrain', 'ssl_pretrain', 'manual_baseline'):
        folder = root/name/'drive_to_stare/seed_2026'
        last = torch.load(folder/'checkpoints/final.pt', weights_only=True)
        assert (folder/'checkpoints/best.pt').is_file()
        assert (folder/'training_curve.png').is_file()
        assert len(list((folder/'test').glob('*.prob.npy'))) == 20
        if name == 'pseudo_pretrain':
            assert last['ema_steps'] == 0 and same_training_state(last['model'], last['teacher'])
        else:
            assert last['ema_steps'] == 2
    with (root/'dataset_summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 and all(r['delta_manual'] and r['threshold'] == '0.5' for r in rows)
    assert set(METRICS) <= rows[0].keys()
    main([*args, '--resume'])
    assert tests == [['stare']*20]*3
    with pytest.raises(ValueError, match='指纹'):
        main([*args, '--resume', '--no-ema'])
