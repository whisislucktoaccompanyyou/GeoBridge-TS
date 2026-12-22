"""One miniature study exercises reuse, fallback, native fit and isolation."""
import csv
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch

from data.fives_e6_e8 import load_config, prepare, read
from training import fives_e6_e8 as old
from training.fives_pseudo_only import run


def test_pseudo_only(tmp_path, monkeypatch):
    cfg = load_config(output=tmp_path/'history', smoke=True)
    data = prepare(cfg)
    history, dest = Path(cfg['output_dir']), tmp_path/'e9'
    jobs = {job['id']: job for job in old.make_plan(cfg, data)}
    job = jobs['2026_E8_pretrain']
    old.run_training(cfg, data, job, history, 'cpu')
    test = dict(id='evaluate_'+job['id'], source=job['id'], steps=8)
    old.run_evaluation(cfg, data, test, history, 'cpu')
    monkeypatch.setattr(old, 'diagnose', lambda *a, **k: pytest.fail('manual validation during E9'))
    run(dest, history, 2026, 'cpu', mock=True)
    assert not (dest/'jobs'/job['id']).exists()
    assert read(dest/'jobs/2026_E6_pretrain/training_result.json')['selected_val_dice'] is None
    assert read(dest/'E9-A/16/fives/summary.json')['reused'] == 4
    assert read(dest/'E9-B/6/kaggle/summary.json')['total'] == 2
    assert len(list(dest.glob('E9-*/*/kaggle/*.compare.png'))) == 8
    with (dest/'all_metrics.csv').open(encoding='utf-8-sig') as stream:
        assert len(list(csv.DictReader(stream))) == 20
    with ZipFile(dest/'模拟_实验九结果汇总.xlsx') as book:
        assert len([p for p in book.namelist() if p.startswith('xl/worksheets/sheet')]) == 5
    assert read(dest/'status.json')['state'] == 'completed'


def test_fr_unet_bundle(tmp_path, monkeypatch):
    pytest.importorskip('cv2')
    import numpy as np
    from PIL import Image
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/fr_unet'))
    import batch
    import kaggle_part01 as inference

    model = inference.load_model('cpu')
    with torch.inference_mode():
        assert model(torch.zeros(1, 1, 32, 32)).shape == (1, 1, 32, 32)
    photo = tmp_path/'sample.jpeg'
    Image.new('RGB', (80, 48), 'white').save(photo)
    monkeypatch.setattr(batch, 'predict', lambda net, a: np.full_like(a, .75))
    paths = (photo, tmp_path/'sample.png', tmp_path/'sample.npy', tmp_path/'sample.json')
    protocol = dict(dtype='float16')
    assert batch.one(model, *paths, protocol) == (1., False)
    assert batch.one(model, *paths, protocol) == (1., True)
    assert np.load(paths[2]).shape == (48, 80)
