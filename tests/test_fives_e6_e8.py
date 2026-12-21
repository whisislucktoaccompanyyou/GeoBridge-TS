from pathlib import Path

import numpy as np
import pytest
import torch

from configuration import sha256
from data.fives_e6_e8 import canonical, load_config, prepare, read, select_e7, unique
from data.fives_four_methods import read_jsonl
from data.fundus_manifest import atomic_json
from scripts.run_fives_e6_e8 import simulate
from training import fives_e6_e8 as engine
from training.checkpoints import same_training_state
from training.fives_e6_e8_reports import UNKNOWN, bootstrap, compare, export, load_scores
from training.fives_teacher import evaluate_teacher, mock_manifest


@pytest.fixture
def study(tmp_path):
    cfg = load_config(output=tmp_path, smoke=True)
    data = prepare(cfg)
    return cfg, data, Path(cfg['output_dir']), engine.make_plan(cfg, data)


def test_official_plan_pairs_all_budgets_and_blocks_tests():
    cfg = load_config()
    cfg['seeds'] = [2026, 2027]
    data = dict(counts=dict(E6=920, E7=1840, E8=920, fives_test=200, drive_test=20, stare_test=20))
    jobs = engine.make_plan(cfg, data)
    training = [j for j in jobs if j['kind'] != 'evaluate']
    for seed in cfg['seeds']:
        pre = [j for j in training if j['seed'] == seed and j['kind'] == 'pretrain']
        fine = [j for j in training if j['seed'] == seed and j['kind'] == 'finetune']
        assert [j['three_epochs'] for j in pre] == [2760, 5520, 2760]
        assert all(j['steps'] == 23103 for j in pre)
        assert len(fine) == 12
        for job in fine:
            assert job['deps'] == [f"{seed}_{job['method']}_pretrain"]
            assert job['steps'] == 8000
    assert all(j['deps'] == [r['id'] for r in training] for j in jobs if j['kind']=='evaluate')


def test_replacement_identity_and_quota():
    row = dict(sample_id='kaggle_kaggle_1_left', image_path='a/part_01/1_left.jpg',
               pseudo_status='accepted', pseudo_source='local_import_new_part_01',
               pseudo_mask_path='b/1_left.png', label_sha256='a', pseudo_sha256='a')
    assert canonical(row)['sample_id'] == 'kaggle_1_left'
    with pytest.raises(ValueError):
        canonical(dict(row, pseudo_source='local_import'))
    new = [dict(features=[i, 0, 0, 0]) for i in (0, 2)]
    old = [dict(sample_id=str(i), part='part_02' if i < 3 else 'part_03',
                features=[i, 99, 1, 1], image_sha256='a', label_sha256='b') for i in range(5)]
    selected, stats = select_e7(new, old, 3)
    assert stats['selected'] == {'part_02': 2, 'part_03': 1}
    assert [r['sample_id'] for r in selected] == ['1','0','3']
    fixed, _ = select_e7(new, old, 1, [dict(sample_id='4')])
    assert fixed[0]['sample_id'] == '4'
    with pytest.raises(ValueError, match='缺口'):
        select_e7(new, old, 7)
    with pytest.raises(ValueError, match='四分位'):
        select_e7(new[:1], old, 1)
    with pytest.raises(ValueError, match='重复'):
        unique([row, row])


def test_pool_nesting_cache_and_manifest_guard(study):
    cfg, data, root, _ = study
    paths = data['paths']
    assert sha256(paths['E6']) == sha256(paths['E8'])
    assert read_jsonl(paths['E6']) == read_jsonl(paths['E7'])[:2]
    assert read_jsonl(paths['train_4']) == read_jsonl(paths['train_8'])[:4]
    human = [r for key in ('validation', 'training_pool', 'drive_test', 'stare_test', 'fives_test')
             for r in read_jsonl(paths[key])]
    unique(human+read_jsonl(paths['E7']), 'image_sha256')
    assert len(list((root/'data/blind').glob('*.png'))) == 3
    assert prepare(cfg) == data
    target = Path(paths['E6'])
    original = target.read_bytes()
    target.write_bytes(original+b'\n')
    with pytest.raises(ValueError, match='改变'):
        prepare(cfg)
    target.write_bytes(original)
    Path(read_jsonl(paths['E7'])[0]['cached_mask']).write_bytes(b'damaged')
    with pytest.raises(ValueError, match='改变'):
        prepare(cfg)


def test_exact_resume_after_failure_and_earliest_tie(study, monkeypatch):
    cfg, data, root, jobs = study
    job = jobs[0]
    reference = root/'reference'
    engine.run_training(cfg, data, job, reference, 'cpu')
    original = engine.save_state

    def interrupt(path, state):
        original(path, state)
        if path.name == 'last.pt' and state['step'] == 4:
            raise RuntimeError('interrupted')

    with monkeypatch.context() as mp:
        mp.setattr(engine, 'save_state', interrupt)
        with pytest.raises(RuntimeError, match='interrupted'):
            engine.run_training(cfg, data, job, root, 'cpu')
    engine.run_training(cfg, data, job, root, 'cpu')
    a, b = [torch.load(p/'jobs'/job['id']/'last.pt', weights_only=False) for p in (root, reference)]
    for key in ('model', 'optimizer', 'sampler', 'trace', 'visits', 'curve'):
        assert same_training_state(a[key], b[key])
    fine = next(j for j in jobs if j['kind'] == 'finetune')
    monkeypatch.setattr(engine, 'diagnose', lambda *a, **k: dict(dice=.6, recall=.5, precision=.4))
    engine.run_training(cfg, data, fine, root, 'cpu')
    result = read(root/'jobs'/fine['id']/'training_result.json')
    assert result['selected_step'] == 0 and result['used_finetune_updates'] is False


def test_smoke_end_to_end_and_teacher_alignment(study):
    cfg, data, root, jobs = study
    with pytest.raises(ValueError, match='选模未完成'):
        engine.execute(cfg, data, jobs[-1], root, 'cpu')
    simulate(cfg, data, jobs, root, False)
    simulate(cfg, data, jobs, root, True)
    paired = []
    for job in jobs[:3]:
        folder = root/'jobs'/job['id']
        result = read(folder/'training_result.json')
        paired.append((result['trace'], result['base_sha256']))
        assert torch.load(folder/'three_epochs.pt', weights_only=True)['step'] == job['three_epochs']
        state = torch.load(folder/'selected.pt', weights_only=True)
        engine.build_model(cfg).load_state_dict(state['model'], strict=True)
        assert state['step'] == job['steps']
        assert (result['final']['auxiliary'] is None) == (job['method'] == 'E8')
        assert (folder/'validation'/'16'/'thresholds.csv').exists()
    assert paired[0] == paired[2]
    dest = export(root)
    report = read(dest/'results.json')
    assert report['mock'] and not (root/'reports').exists()
    assert len([r for r in report['rows'] if r['primary']]) == 1
    for domain in ('drive', 'stare', 'fives'):
        assert {r['method'] for r in report['rows'] if r['domain'] == domain} == {
            'E6','E7','E8','H','T','T_0.5'}
    manifest = mock_manifest(data, root)
    spec = read(manifest)
    spec['predictions'].pop()
    atomic_json(manifest, spec)
    with pytest.raises(ValueError, match='ID'):
        evaluate_teacher(root, data, manifest)


def test_binary_teacher_does_not_fabricate_auc(study):
    cfg, data, root, jobs = study
    path = mock_manifest(data, root)
    spec = read(path)
    for entry in spec['predictions']:
        del entry['probability']
    atomic_json(path, spec)
    evaluate_teacher(root, data, path)
    summary = read(root/'teacher/drive/summary.json')
    assert summary['deployed']['pr_auc'] is None and summary['unified'] is None
    assert not (root/'teacher/drive/threshold_05.csv').exists()
    row = dict(sample_id='x', height=2, width=4)
    box = dict(top=1, left=0, height=2, width=4, original_height=2, original_width=4, canvas=4)
    arr = np.arange(16, dtype=np.uint8).reshape(4, 4)
    assert np.array_equal(engine.restore_map(arr, row, box, True), arr[1:3])
    with pytest.raises(ValueError, match='尺寸'):
        engine.restore_map(arr, row)


def test_paired_statistics_missing_values_and_strict_endpoints(tmp_path):
    cfg = load_config()
    s = np.array([[.75, .875], [.875, .75]])
    f = s+.01
    t = np.array([[.75, .75]])
    out, stats = compare(s, dict(F=f,T=t,H=s), cfg)
    assert out['pass_F'] is False and out['pass_T'] is True and out['pass_H'] is False
    assert out['joint'] is False and out['above_target'] is True
    assert stats['T']['low'] == stats['T']['high'] == .0625
    assert len(stats['T']['seed_values']) == 2
    out, _ = compare(np.array([[.8, .8]]), dict(F=t), cfg)
    assert out['above_target'] is False and out['joint'] == UNKNOWN
    assert bootstrap([[.5,.7,.9]], cfg, ['a','a','b'])['units'] == 2
    path = tmp_path/'metrics.csv'
    path.write_text('sample_id,dice\nx,0.7\n', encoding='utf-8')
    with pytest.raises(ValueError, match='缺图'):
        load_scores(path, ['x','y'], [])
    path.write_text('sample_id,dice\nx,\n', encoding='utf-8')
    with pytest.raises(ValueError, match='未定义'):
        load_scores(path, ['x'], [])
