import csv

import numpy as np
import pytest
import torch
from PIL import Image

from model.method_suite import SharedEncoderHeads, StructureAuxUNet
from training.suite_evaluation import METRICS, test_student, validate


CFG = dict(data=dict(patch_size=8, patch_overlap=0.5, full_image_size=16))


class TwoStages(torch.nn.Module):
    """Stage one deliberately gives the opposite of the red-channel answer."""

    def forward(self, x):
        assert not self.training and not torch.is_grad_enabled()
        assert x.shape[1] == 3 and 0 <= x.min() <= x.max() <= 1
        logits = (x[:, :1] - .5) * 6
        return dict(logits=logits, stage1_logits=-logits)


def _row(folder, sid='sample', width=19, height=7, split='test', empty=False):
    mask = np.zeros((height, width), np.uint8)
    if not empty:
        mask[1:-1, ::2] = 255
    rgb = np.stack((mask, 255 - mask, mask), axis=-1)
    # Stored in a rotated frame. EXIF tag 6 turns it clockwise on loading.
    exif = Image.Exif()
    exif[274] = 6
    row = dict(sample_id=sid, split=split, width=width, height=height,
               image_path=folder / f'{sid}.png', gt_mask_path=folder / f'{sid}.gt.png',
               fov_path=folder / f'{sid}.fov.png')
    Image.fromarray(np.rot90(rgb)).save(row['image_path'], exif=exif)
    Image.fromarray(mask).save(row['gt_mask_path'])
    Image.fromarray(np.full_like(mask, 255)).save(row['fov_path'])
    return row, mask


@pytest.mark.parametrize('patch,width,height', [(True, 19, 7), (True, 3, 5), (False, 16, 9)])
def test_native_coordinates_exif_threshold_and_output_files(tmp_path, patch, width, height):
    row, truth = _row(tmp_path, width=width, height=height)
    model = TwoStages()
    assert validate(model, [dict(row, split='val')], CFG, 'cpu', patch) == 1.
    assert model.training
    out = tmp_path / 'results'
    empty, _ = _row(tmp_path, sid='empty', width=width, height=height, empty=True)
    summary = test_student(model, [row, empty], CFG, 'cpu', patch, out)
    assert summary['threshold'] == .5 and summary['total_samples'] == 2
    assert set(summary['equal_image_mean']) == set(METRICS)
    assert summary['defined_samples']['dice'] == 1
    assert summary['defined_samples']['accuracy'] == 2
    assert summary['equal_image_mean']['dice'] == 1.
    with (out / 'metrics.csv').open(encoding='utf-8-sig', newline='') as stream:
        results = list(csv.DictReader(stream))
    assert [r['sample_id'] for r in results] == ['sample', 'empty']
    assert results[1]['roc_auc'] == ''
    for suffix in ('prob', 'mask', 'error', 'overlay'):
        with Image.open(out / f'sample.{suffix}.png') as saved:
            assert saved.size == (width, height)
            if suffix == 'mask':
                np.testing.assert_array_equal(np.asarray(saved), truth)
    prob = np.load(out / 'sample.prob.npy')
    assert prob.shape == truth.shape and prob.dtype == np.float32
    np.testing.assert_allclose(prob, 1 / (1 + np.exp(3 - truth / 255. * 6)), atol=1e-6)


def test_sliding_windows_average_probabilities_and_cover_last_column(tmp_path):
    class LocalRamp(torch.nn.Module):
        def forward(self, x):
            return torch.arange(8, dtype=x.dtype).expand(1, 1, 8, 8)

    row, _ = _row(tmp_path, width=14, height=8)
    test_student(LocalRamp(), [row], CFG, 'cpu', True, tmp_path / 'test')
    prob = np.load(tmp_path / 'test' / 'sample.prob.npy')
    # Width 14 gives starts 0, 4 and 6. Global column 7 has three contributors.
    expected = torch.tensor([7., 3., 1.]).sigmoid().mean().item()
    np.testing.assert_allclose(prob[:, 7], expected, atol=1e-6)
    np.testing.assert_allclose(prob[:, -1], torch.tensor(7.).sigmoid().item())


@pytest.mark.parametrize('model_type,head', [(SharedEncoderHeads, 'pseudo_head'),
                                             (StructureAuxUNet, 'structure_head')])
def test_auxiliary_heads_are_never_called(tmp_path, model_type, head):
    model = model_type(base_channels=2, depth=1)
    getattr(model, head).register_forward_pre_hook(lambda *_: pytest.fail('auxiliary head used'))
    row, _ = _row(tmp_path, width=13, height=9)
    test_student(model, [row], CFG, 'cpu', False, tmp_path / 'test')


def test_reject_incorrect_split_before_opening_any_pixels(tmp_path):
    with pytest.raises(ValueError, match='val'):
        validate(TwoStages(), [dict(split='val'), dict(split='test')], CFG, 'cpu', False)
    with pytest.raises(ValueError, match='test'):
        test_student(TwoStages(), [dict(split='train')], CFG, 'cpu', True, tmp_path)


def test_fov_masks_errors_and_overlay(tmp_path):
    row, truth = _row(tmp_path, width=16, height=9)
    modified = truth.copy()
    modified[1, :3] = [0, 255, 0]
    valid = np.full_like(truth, 255)
    valid[1, 2] = 0
    Image.fromarray(modified).save(row['gt_mask_path'])
    Image.fromarray(valid).save(row['fov_path'])
    summary = test_student(TwoStages(), [row], CFG, 'cpu', False, tmp_path / 'test')
    assert summary['equal_image_mean']['accuracy'] == 1 - 2 / (truth.size - 1)
    with Image.open(tmp_path / 'test' / 'sample.error.png') as error:
        assert error.getpixel((0, 1)) == (0, 0, 255)
        assert error.getpixel((1, 1)) == (255, 0, 0)
        assert error.getpixel((2, 1)) == (0, 0, 0)
        assert error.getpixel((4, 1)) == (0, 255, 0)
    with Image.open(tmp_path / 'test' / 'sample.overlay.png') as overlay:
        assert overlay.getpixel((2, 1)) == (255, 0, 255)
