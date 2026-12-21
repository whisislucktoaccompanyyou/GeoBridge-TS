import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from data.fives_four_methods import load_config,prepare,subset_split,read_jsonl
from training.fives_four_methods import (make_plan,run_training,run_evaluation,build_model,
                                       teacher_losses,base_weights,sample_cached)
from scripts.status_fives_four_methods import estimate


def fixture(tmp_path):
    cfg=load_config(output=tmp_path,smoke=True)
    data=prepare(cfg)
    jobs=make_plan(cfg,data)
    return cfg,data,{j['id']:j for j in jobs}


def test_subsets_are_nested_balanced_and_never_include_validation():
    rows=[dict(sample_id=f'{c}{i}',category=c) for c in 'ADGN' for i in range(8)]
    subsets,val,pool=subset_split(rows,4,[4,8,16,28],2026,2026)
    validation={r['sample_id'] for r in val}
    previous=set()
    for count,group in subsets.items():
        ids={r['sample_id'] for r in group}
        assert previous<=ids and not ids&validation and len(ids)==int(count)
        assert all(sum(r['category']==c for r in group)==int(count)//4 for c in 'ADGN')
        previous=ids
    assert not validation&{r['sample_id'] for r in pool}


def test_plan_has_only_approved_final_methods_and_test_barrier(tmp_path):
    cfg,data,jobs=fixture(tmp_path)
    final=[j for j in jobs.values() if j['kind']!='evaluate' and j['count'] is not None and j['method']!='warmup']
    assert len(final)==len(cfg['counts'])*4
    training={j['id'] for j in jobs.values() if j['kind']!='evaluate'}
    assert all(set(j['deps'])==training for j in jobs.values() if j['kind']=='evaluate')
    assert jobs['baseline_4']['deps']==jobs['teacher_4']['deps']==['warmup_4']
    assert jobs['pseudo_4']['deps']==jobs['pseudo_8']['deps']==['pretrain_pseudo']
    assert jobs['pretrain_pseudo']['steps']==data['counts']['kaggle_accepted']*cfg['pretrain_epochs']


def test_teacher_predictions_actually_change_student_gradient_and_teacher_is_frozen():
    cfg=load_config(smoke=True)
    student=build_model(cfg)
    teacher=copy.deepcopy(student).eval().requires_grad_(False)
    batch=dict(image=torch.rand(2,3,32,32),mask=torch.randint(0,2,(2,1,32,32)).float(),valid=torch.ones(2,1,32,32))
    # Force a confident teacher to verify that consistency contributes gradients.
    with torch.no_grad():teacher.head.weight.zero_();teacher.head.bias.fill_(4.)
    pseudo,consistency,_=teacher_losses(student,teacher,batch,cfg,2026)
    student.zero_grad();consistency.backward()
    gradient1=student.head.bias.grad.clone()
    with torch.no_grad():teacher.head.bias.fill_(-4.)
    _,consistency,_=teacher_losses(student,teacher,batch,cfg,2026)
    student.zero_grad();consistency.backward()
    assert gradient1.item()<0<student.head.bias.grad.item()
    assert all(p.grad is None for p in teacher.parameters())


def test_continuations_share_warmup_and_resume_exact_training_state(tmp_path,monkeypatch):
    from training import fives_four_methods as engine
    from training.checkpoints import same_training_state
    cfg,data,jobs=fixture(tmp_path);root=Path(cfg['output_dir'])
    run_training(cfg,data,jobs['warmup_4'],root,'cpu')
    captures=[];original=engine.save_state
    def capture(path,state):
        original(path,state)
        if Path(path).name=='last.pt' and state['step']==1:
            captures.append(Path(path).read_bytes())
    with monkeypatch.context() as mp:
        mp.setattr(engine,'save_state',capture)
        run_training(cfg,data,jobs['teacher_4'],root,'cpu')
    folder=root/'jobs/teacher_4';last=folder/'last.pt'
    expected=torch.load(last,weights_only=False)
    assert expected['teacher'] and expected['step']==2
    last.write_bytes(captures[0])
    run_training(cfg,data,jobs['teacher_4'],root,'cpu',resume=True)
    restored=torch.load(last,weights_only=False)
    assert same_training_state(expected['model'],restored['model'])
    assert same_training_state(expected['teacher'],restored['teacher'])
    assert same_training_state(expected['optimizer'],restored['optimizer'])
    run_training(cfg,data,jobs['baseline_4'],root,'cpu')
    a=json.loads((folder/'training_result.json').read_text())
    b=json.loads((root/'jobs/baseline_4/training_result.json').read_text())
    assert a['initialization']==b['initialization']


def test_structure_pretraining_exports_strict_base_model_and_external_test_rows(tmp_path):
    cfg,data,jobs=fixture(tmp_path);root=Path(cfg['output_dir'])
    run_training(cfg,data,jobs['pretrain_structure'],root,'cpu')
    state=torch.load(root/'jobs/pretrain_structure/selected.pt',weights_only=True)
    assert not any(k.startswith('structure_head.') for k in state['model'])
    build_model(cfg).load_state_dict(state['model'],strict=True)
    run_training(cfg,data,jobs['structure_4'],root,'cpu')
    run_evaluation(cfg,data,jobs['evaluate_structure_4'],root,'cpu')
    for domain in ('fives','drive','stare'):
        summary=json.loads((root/f'jobs/evaluate_structure_4/{domain}/summary.json').read_text())
        test=read_jsonl(data['paths'][domain+'_test'])
        assert summary['total_samples']==len(test) and summary['mock'] is True
        assert set(summary['test_label_hashes'])=={r['sample_id'] for r in test}
        assert all(r['split']=='test' for r in test)
    train_ids={r['sample_id'] for r in read_jsonl(data['paths']['train_4'])}
    assert not train_ids&{r['sample_id'] for r in read_jsonl(data['paths']['validation'])}


def test_eta_includes_dependency_barrier_and_uses_two_devices():
    jobs=[dict(id='a',kind='warmup',steps=10,deps=[]),dict(id='b',kind='warmup',steps=10,deps=[]),
          dict(id='test',kind='evaluate',steps=10,deps=['a','b'])]
    states={j['id']:dict(state='queued') for j in jobs}
    duration,rough=estimate(jobs,states,{},2)
    assert duration==pytest.approx(10*.12+10*1.5) and rough
