import copy
import json
from types import SimpleNamespace

import pytest
import torch

from configuration import generation_config, public_config
from data.fundus_manifest import atomic_json
from scripts import run_8k_2b_comparison as entry
from training.smoke import run_smoke
from training.stages import Pipeline
from training.generator_validation import make_plan
from training.checkpoints import read_checkpoint, model_fingerprint


def test_two_methods_share_g0_export_both_and_resume(base, tmp_path, monkeypatch):
    source = tmp_path/'source'
    holder = {}
    run_smoke(base, source, before_student=lambda pipeline: holder.update(pipeline=pipeline))
    original = holder['pipeline']
    original.synthesize(feedback_round=2)
    original.train('train-student-teacher', feedback_round=2)
    from model.segmentation_core import SegmentationCore
    from training.checkpoints import load_model
    from training.evaluation import evaluate
    warmup=read_checkpoint(source/'checkpoints/warmup_best.pt',original.cfg)
    warmup_model=load_model(warmup,'student',SegmentationCore(original.cfg))
    test_rows=[r for r in original.rows if r['split']=='test' and r.get('gt_mask_path')]
    baseline=evaluate(warmup_model,test_rows,original.size,'cpu',original.cfg['evaluation']['threshold'],source/'evaluation/warmup')
    old=copy.deepcopy(original.cfg)
    atomic_json(source/'launch_config.json',public_config(old))
    atomic_json(source/'import_report.json',dict(kaggle_images=4,accepted_masks=2))
    cfg=copy.deepcopy(old)
    run_dir=tmp_path/'new'
    cfg['paths']['run_dir']=str(run_dir)
    cfg['training'].update(conditional_discriminator=True, discriminator_lr=old['training']['discriminator_lr']*.25,
        generator_reference_policy='different_training_subject', generator_holdout_subjects=[],
        keep_generator_checkpoints=True,generator_checkpoint_policy='proxy_best')
    plan=make_plan(original,1,1)
    monkeypatch.setattr(entry,'preflight',lambda args:(old,copy.deepcopy(cfg),plan))
    args=SimpleNamespace(source_run=source,run_dir=run_dir,results_dir=tmp_path/'report',device='cpu',
        check_only=False,g0_steps=2,student_steps=2,validate_every=1)
    entry.run(args)
    report=args.results_dir
    result=json.loads((report/'result.json').read_text())
    assert len(result)==6
    assert result['strict_2b']['real_test']['samples']==1
    assert result['strict_2b']['synthetic_structure']['samples']==2
    assert result['student_synthetic_structure']['samples']==2
    overview=json.loads((report/'对照图说明.json').read_text())
    assert overview['real_test']['initial_warmup_student']==baseline['dice']
    assert (report/'8k_2B_真实测试集方法对照.jpg').is_file()
    for method in (entry.STRICT,entry.FEEDBACK):
        assert len(list((report/method/'分割图').glob('*.png')))==2
        assert len(list((report/method/'逐图对照').glob('*.jpg')))==2
        assert (report/method/'合成图逐图Dice.csv').exists()
    state=read_checkpoint(run_dir/'checkpoints/teacher_init.pt',json.loads((run_dir/'launch_config.json').read_text()))
    source_state=torch.load(entry.source_student_path(source),map_location='cpu',weights_only=False)
    assert state['model_fingerprints']['student']==source_state['model_fingerprints']['student']
    assert not (run_dir/'checkpoints/bridge_last.pt').exists()
    metadata=json.loads(next((run_dir/'synthetic').glob('*.json')).read_text())
    assert metadata['gpg']==[] and 'bridge' not in metadata['model_fingerprints']
    assert json.loads((run_dir/'status.json').read_text())['state']=='complete'
    first=read_checkpoint(run_dir/'round_02/checkpoints/student_last.pt',state['config'])
    # Completed invocation is idempotent; no additional optimizer updates.
    entry.run(args)
    second=read_checkpoint(run_dir/'round_02/checkpoints/student_last.pt',state['config'])
    assert first['model_fingerprints']==second['model_fingerprints']
    assert second['step']==4
    # Partial export restarts reuse valid records and rebuild a missing mask.
    pipeline=Pipeline(state['config'])
    student=entry.load_model(first,'student',entry.SegmentationCore(state['config']))
    mask=next((report/entry.FEEDBACK/'分割图').glob('*.png'))
    expected=mask.read_bytes()
    mask.unlink()
    entry.export_synthetic(pipeline,student,report/entry.FEEDBACK,report/'00_共用G0合成图')
    assert mask.read_bytes()==expected


def test_g0_cache_fingerprint_does_not_match_bridge(base):
    cfg=copy.deepcopy(base)
    before=generation_config(cfg)
    cfg['synthesis']['generator']='g0'
    assert generation_config(cfg)!=before
