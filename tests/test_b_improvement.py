import copy
import json
import shutil
from types import SimpleNamespace

import pytest
import torch

from configuration import public_config
from data.fundus_manifest import atomic_json
from model.ot_bridge.bridge import sample_bridge
from model.segmentation_core import InitialGenerator, make_discriminator, freeze, SegmentationCore
from training.checkpoints import read_checkpoint, import_weights, model_fingerprint
from training.generator_validation import make_plan
from training.smoke import run_smoke
from training.generator_gradients import loss_gradient_diagnostics


def smoke_pipeline(base, folder):
    holder = {}
    run_smoke(base, folder, before_student=lambda pipeline: holder.update(pipeline=pipeline))
    return holder['pipeline']


def test_budget_extension_keeps_optimizer_and_invalidates_old_bridge(base, tmp_path):
    pipeline = smoke_pipeline(base, tmp_path)
    pipeline.cfg['training']['g0_steps'] = 4
    pipeline.train('train-g0', resume=True)
    state = read_checkpoint(pipeline.ckpt('train-g0'), pipeline.cfg)
    assert state['step'] == 4
    assert next(iter(state['optimizers']['g0']['state'].values()))['step'] == 4
    with pytest.raises(ValueError, match='上游'):
        pipeline.generation_dependencies()
    pipeline.cfg['training']['g0_reconstruction_weight'] = 2.
    with pytest.raises(ValueError, match='阶段训练配置'):
        read_checkpoint(pipeline.ckpt('train-g0'), pipeline.cfg)


def test_round_boundary_survives_student_budget_change(base, tmp_path):
    pipeline = smoke_pipeline(base, tmp_path)
    pipeline.cfg['training']['student_steps'] = 3
    pipeline.synthesize(feedback_round=2)
    pipeline.train('train-student-teacher', feedback_round=2)
    path = pipeline.round_dir(2)/'checkpoints/student_last.pt'
    state = read_checkpoint(path, pipeline.cfg)
    assert state['round_info'] == dict(index=2, start=2, end=5)
    assert state['step'] == 5
    pipeline.cfg['training']['student_steps'] = 4
    pipeline.synthesize(resume=True, feedback_round=2)
    pipeline.train('train-student-teacher', resume=True, feedback_round=2)
    state = read_checkpoint(path, pipeline.cfg)
    assert state['round_info'] == dict(index=2, start=2, end=6)
    assert state['step'] == 6
    assert next(iter(state['optimizers']['student']['state'].values()))['step'] == 6


def test_discriminator_condition_migration_preserves_initial_function(base, tmp_path):
    pipeline = smoke_pipeline(base, tmp_path)
    state = read_checkpoint(pipeline.ckpt('train-g0'), pipeline.cfg)
    cfg = copy.deepcopy(pipeline.cfg)
    cfg['training']['conditional_discriminator'] = True
    models = dict(g0=InitialGenerator(cfg), discriminator=make_discriminator(cfg))
    provenance = import_weights(pipeline.ckpt('train-g0'), models, cfg, pipeline.data_version, 'train-g0')
    assert provenance['optimizer_reset']
    assert model_fingerprint(models['g0']) == state['model_fingerprints']['g0']
    old = make_discriminator(pipeline.cfg)
    old.load_state_dict(state['models']['discriminator'])
    image = torch.randn(1, 1, 32, 32)
    mask = torch.rand_like(image)
    torch.testing.assert_close(old(image), models['discriminator'](torch.cat([image, mask], 1)))


def test_brownian_sampler_terminal_variance_and_disabled_gpg():
    class Oracle:
        def predict_endpoint(self, state, time, source, geometry):
            return torch.ones_like(state)
    source = torch.zeros(20000, 1, 1, 1)
    cfg = dict(delta=.001, sampling_steps=10, reference_variance=.01, sampler='brownian')
    terminal = []
    def observe(step, time, state, endpoint, corrected):
        if step == 10:
            terminal.append(state)
    final, records = sample_bridge(Oracle(), source, source.repeat(1, 4, 1, 1), source,
        torch.ones_like(source), torch.ones_like(source), None, cfg, dict(enabled=False, every=5),
        torch.Generator().manual_seed(15), observer=observe)
    assert records == [] and torch.equal(final, torch.ones_like(final))
    assert abs(float(terminal[0].mean())-.999) < .0001
    assert abs(float(terminal[0].var())/(.01*.999*.001)-1) < .05


def test_fixed_diagnostics_and_new_runner_on_mock_data(base, tmp_path, monkeypatch):
    from scripts import run_b_improvement as entry
    source = tmp_path/'source'
    pipeline = smoke_pipeline(base, source)
    old = copy.deepcopy(pipeline.cfg)
    atomic_json(source/'launch_config.json', public_config(old))
    cfg = copy.deepcopy(old)
    output = tmp_path/'improvement'
    cfg['paths']['run_dir'] = str(output)
    plan = make_plan(pipeline, 1, 1)
    cfg['training'].update(conditional_discriminator=True, generator_reference_policy='different_training_subject',
        generator_holdout_subjects=[], bridge_background_weight=.1,
        teacher_initialization='best')
    cfg['bridge']['sampler'] = 'brownian'
    cfg['gpg']['times'] = [.4, .9]
    # Two mock training subjects supply both conditions and cross-subject references.
    # Production additionally excludes the 16 monitoring subjects from B updates.
    monkeypatch.setattr(entry, 'preflight', lambda args: (old, cfg, plan))
    args = SimpleNamespace(source_run=source, run_dir=output, phase='b', preflight_only=False,
                           device='cpu', diagnostic_samples=1, diagnostic_seeds=1)
    entry.run(args)
    status = json.loads((output/'status.json').read_text())
    assert status['state'] == 'complete'
    assert (output/'checkpoints/warmup_best.pt').is_file()
    assert (output/'diagnostics/baseline/comparison.jpg').is_file()
    assert (output/'diagnostics/train-bridge/step_000002/summary.json').is_file()
    assert (output/'diagnostics/final_g0_2_bridge_2/comparison.jpg').is_file()
    from training.stages import Pipeline
    improved = Pipeline(cfg)
    states, _ = improved.generation_dependencies()
    best = read_checkpoint(output/'checkpoints/warmup_best.pt', cfg)
    assert states['init-teacher']['model_fingerprints']['teacher'] == best['model_fingerprints']['student']
    # Re-running the completed B phase reuses the existing trained checkpoints.
    entry.run(args)
    assert read_checkpoint(output/'checkpoints/g0_last.pt', cfg)['step'] == 2


def test_generator_snapshots_proxy_selection_and_resume_repair(base, tmp_path):
    from training.stages import Pipeline
    source = smoke_pipeline(base, tmp_path/'source')
    cfg = copy.deepcopy(source.cfg)
    cfg['paths']['run_dir'] = str(tmp_path/'snapshots')
    cfg['training'].update(g0_steps=3, keep_generator_checkpoints=True,
        generator_checkpoint_policy='proxy_best', gradient_diagnostics_every=1)
    pipeline = Pipeline(cfg)
    def validate(stage, step, models, frozen):
        torch.rand(10)  # Validation must preserve the training RNG.
        models['g0' if stage == 'train-g0' else 'bridge'].eval()
        return dict(summary='controlled-regression-fixture',
                    quality=dict(score=.9 if step == 1 else .1))
    source_path = source.ckpt('train-g0')
    pipeline.train('train-g0', init_from=source_path, validate_generator=validate)
    checkpoints = pipeline.run/'checkpoints'
    assert all((checkpoints/f'g0_step_{step:06d}.pt').is_file() for step in range(4))
    best = read_checkpoint(checkpoints/'g0_best.pt', cfg)
    assert best['step'] == 1
    selected, digest = pipeline.dependency('train-g0')
    assert selected['step'] == 1
    latest = read_checkpoint(checkpoints/'g0_last.pt', cfg)
    assert latest['step'] == 3 and latest['generator_selection']['step'] == 1
    rows = [json.loads(line) for line in (pipeline.run/'training.jsonl').read_text().splitlines()]
    assert all('loss_gradients' in row and 'gradient_norms_before_clip' in row for row in rows)
    # Simulate interruption after committing last, before publishing best and its JSON.
    last = checkpoints/'g0_last.pt'
    last.unlink()
    shutil.copyfile(checkpoints/'g0_step_000002.pt', last)
    (checkpoints/'g0_best.pt').unlink()
    (checkpoints/'g0_selection.json').unlink()
    pipeline.train('train-g0', resume=True, init_from=source_path, validate_generator=validate)
    resumed = read_checkpoint(last, cfg)
    assert resumed['model_fingerprints'] == latest['model_fingerprints']
    assert read_checkpoint(checkpoints/'g0_best.pt', cfg)['step'] == 1
    assert json.loads((checkpoints/'g0_selection.json').read_text())['step'] == 1
    # A selected G0 stays fixed even if the latest G0 advances.
    pipeline.train('warmup-student')
    pipeline.initialize_teacher()
    pipeline.train('train-bridge', init_from=source.ckpt('train-bridge'), validate_generator=validate)
    states, hashes = pipeline.generation_dependencies()
    assert states['train-bridge']['step'] == 1
    assert hashes['train-g0'] == digest
    cfg['training']['g0_steps'] = 4
    pipeline.train('train-g0', resume=True, init_from=source_path, validate_generator=validate)
    assert pipeline.generation_dependencies()[1]['train-g0'] == digest
    cfg['training']['g0_checkpoint'] = str(checkpoints/'g0_step_000002.pt')
    assert pipeline.dependency('train-g0')[0]['step'] == 2
    with pytest.raises(ValueError, match='上游'):
        pipeline.generation_dependencies()


def test_gradient_diagnostic_detects_opposing_losses_without_accumulating(base):
    cfg = copy.deepcopy(base)
    cfg['model']['backend'] = 'tiny'
    generator = InitialGenerator(cfg)
    output = generator.net.net[-1]
    value = output.weight.sum()
    result = loss_gradient_diagnostics(generator, dict(reconstruction=value,
        adversarial=-value, denoising=value*0))
    assert result['cosine_similarities']['reconstruction/adversarial'] == pytest.approx(-1.)
    assert result['cosine_similarities']['reconstruction/denoising'] is None
    assert all(parameter.grad is None for parameter in generator.parameters())


def test_short_study_shares_initial_weights_conditions_and_keeps_both_variants(base, tmp_path, monkeypatch):
    from scripts import run_b_improvement as entry
    source = smoke_pipeline(base, tmp_path/'source')
    old = copy.deepcopy(source.cfg)
    atomic_json(source.run/'launch_config.json', public_config(old))
    plan = make_plan(source, 1, 1)
    def configure_mock(args):
        cfg = copy.deepcopy(old)
        cfg['paths']['run_dir'] = str(args.run_dir)
        cfg['training'].update(keep_generator_checkpoints=True, generator_checkpoint_policy='proxy_best',
            conditional_discriminator=True, gradient_diagnostics_every=1,
            discriminator_lr=old['training']['discriminator_lr']*args.discriminator_lr_scale)
        cfg['bridge']['sampler'] = 'brownian'
        cfg['gpg']['enabled'] = False
        cfg['diagnostics'] = dict(sampling_steps=[25], samplers=['brownian'], compare_gpg=False, monitor_samples=1)
        if getattr(args, 'g0_checkpoint', None) is not None:
            cfg['training']['g0_checkpoint'] = str(args.g0_checkpoint)
        return old, cfg, plan
    monkeypatch.setattr(entry, 'preflight', configure_mock)
    args = SimpleNamespace(source_run=source.run, run_dir=tmp_path/'study', phase='g0-study',
        preflight_only=False, device='cpu', discriminator_lr_scale=1., weaker_discriminator_scale=.25)
    entry.run(args)
    summary = json.loads((args.run_dir/'study_summary.json').read_text())
    assert [item['name'] for item in summary['variants']] == ['reference_d', 'weaker_d']
    first, second = [args.run_dir/name for name in ('reference_d', 'weaker_d')]
    a = torch.load(first/'checkpoints/g0_step_000000.pt', weights_only=False)
    b = torch.load(second/'checkpoints/g0_step_000000.pt', weights_only=False)
    assert a['model_fingerprints'] == b['model_fingerprints']
    assert b['config']['training']['discriminator_lr'] == a['config']['training']['discriminator_lr']*.25
    left, right = [[json.loads(line) for line in (folder/'training.jsonl').read_text().splitlines()]
                   for folder in (first, second)]
    assert [row['condition_id'] for row in left] == [row['condition_id'] for row in right]
    assert left[0]['reconstruction'] == right[0]['reconstruction']
    for folder in (first, second):
        selection = json.loads((folder/'checkpoints/g0_selection.json').read_text())
        assert selection['samples'] == 1
        final_records = json.loads((folder/'diagnostics/final_g0_2/records.json').read_text())
        assert {row['variant'] for row in final_records} == {'g0'}
    entry.run(args)
    assert json.loads((args.run_dir/'status.json').read_text())['state'] == 'complete'
    bridge_args = copy.copy(args)
    bridge_args.phase = 'bridge'
    bridge_args.run_dir = tmp_path/'selected_bridge'
    from pathlib import Path
    bridge_args.g0_checkpoint = Path(summary['variants'][0]['selection']['checkpoint'])
    entry.run(bridge_args)
    status = json.loads((bridge_args.run_dir/'status.json').read_text())
    assert status['state'] == 'complete' and status['phase'] == 'bridge'
    assert status['selected_g0_step'] == summary['variants'][0]['selection']['step']
    records = json.loads((bridge_args.run_dir/'diagnostics/final_g0_2_bridge_2/records.json').read_text())
    assert {row['variant'] for row in records} == {'g0', 'brownian_25_gpg_0'}
    assert all(not row.get('gpg') for row in records)
