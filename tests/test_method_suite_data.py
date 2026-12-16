import builtins
import io
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from data.fundus_manifest import write_manifest
from data.method_suite import (
    audit_kaggle,
    make_cross_domain_rows,
    validate_cross_domain_rows,
    validate_method_sources,
)
from data.suite_smoke import make_suite_fixture


@pytest.fixture
def suite(tmp_path):
    return dict(
        paths=dict(make_suite_fixture(tmp_path / 'fixture'),
                   kaggle_input_manifest='', kaggle_pseudo_manifest=''),
        data=dict(kaggle_parts=['part_01'], near_duplicate_distance=4),
        quality=dict(min_foreground_fraction=0.001, max_foreground_fraction=0.45,
                     max_components=10000),
        mock=True,
    )


def _rows(suite, folder, direction='drive_to_stare'):
    paths = suite['paths']
    return make_cross_domain_rows(paths['drive_root'], paths['stare_images'],
                                  paths['stare_masks'], direction, folder, seed=2026)


def _forbid_reads(monkeypatch, folder):
    """Guard both PIL/builtins.open and pathlib.Path.open, including hash reads."""
    def guard(original):
        def checked(path, *args, **kwargs):
            if isinstance(path, (str, os.PathLike)):
                assert not Path(path).resolve().is_relative_to(folder), path
            return original(path, *args, **kwargs)
        return checked

    monkeypatch.setattr(builtins, 'open', guard(builtins.open))
    monkeypatch.setattr(io, 'open', guard(io.open))


@pytest.mark.parametrize('direction', ['drive_to_stare', 'stare_to_drive'])
def test_bidirectional_split_never_reads_target_labels(suite, tmp_path, direction, monkeypatch):
    source, target = direction.split('_to_')
    paths = suite['paths']
    target_labels = (Path(paths['stare_masks']) if target == 'stare' else
                     Path(paths['drive_root']) / 'training' / '1st_manual')
    _forbid_reads(monkeypatch, target_labels)
    rows = _rows(suite, tmp_path, direction)
    assert Counter((r['domain'], r['split']) for r in rows) == {
        (source, 'train'): 16, (source, 'val'): 4, (target, 'test'): 20,
    }
    assert all(('manual_sha256' in r) == (r['domain'] == source) for r in rows)
    assert rows == _rows(suite, tmp_path, direction)
    rows[0]['split'] = 'test'
    with pytest.raises(ValueError, match='source 16/4'):
        validate_cross_domain_rows(rows, direction)


def test_roles_and_target_hashes_are_enforced(suite, tmp_path):
    rows = _rows(suite, tmp_path)
    train, val, test = [[r for r in rows if r['split'] == split]
                        for split in ('train', 'val', 'test')]
    assert validate_method_sources(train, val, test)
    train[0]['image_sha256'] = test[0]['image_sha256']
    with pytest.raises(ValueError, match='target test image'):
        validate_method_sources(train, val, test)


def test_x_only_does_not_read_or_filter_by_pseudo_labels(suite, tmp_path, monkeypatch):
    references = _rows(suite, tmp_path)
    paths = suite['paths']
    pseudo_dir = Path(paths['kaggle_root']) / 'part_01_分割'
    paths['kaggle_pseudo_manifest'] = str(pseudo_dir / 'absent.jsonl')
    _forbid_reads(monkeypatch, pseudo_dir)
    images, accepted, report = audit_kaggle(suite, references, tmp_path / 'qc',
                                           need_x=True, need_p=False)
    assert len(images) == 4 and not accepted
    assert report['statuses'] == {'image_only': 4}
    assert not report['pseudo_checked']
    assert all('pseudo_mask_path' not in r and 'gt_mask_path' not in r for r in images)


def test_exact_and_reencoded_duplicates_are_excluded_before_pairing(suite, tmp_path):
    references = _rows(suite, tmp_path)
    photos = Path(suite['paths']['kaggle_root']) / 'part_01'
    drive, stare = references[0], references[-1]
    shutil.copyfile(drive['image_path'], photos / '1_left.jpeg')
    with Image.open(stare['image_path']) as source:
        source.save(photos / '2_left.jpeg', quality=100, subsampling=0)
    folder = tmp_path / 'qc'
    images, accepted, report = audit_kaggle(suite, references, folder, need_x=True, need_p=True)
    assert report['references'] == 40
    assert report['statuses'] == {
        'exact_target_test_duplicate': 1, 'near_target_test_duplicate': 1, 'accepted': 2,
    }
    for rows in (images, accepted):
        assert {r['sample_id'] for r in rows} == {'3_left', '4_left'}
    checks = [json.loads(line) for line in (folder / 'audit.jsonl').read_text('utf-8').splitlines()]
    assert checks[0]['matched'] == drive['sample_id']
    assert checks[1]['matched'] == stare['sample_id']
    assert checks[1]['nearest_hamming'] <= 4


def test_pair_quality_and_mask_orientation_do_not_filter_originals(suite, tmp_path):
    references = _rows(suite, tmp_path)
    masks = Path(suite['paths']['kaggle_root']) / 'part_01_分割'
    wrong = masks / '1_left_vessel_mask.png'
    with Image.open(wrong) as original:
        mask = original.copy()
    orientation = Image.Exif()
    orientation[274] = 3  # 180 degrees keeps dimensions unchanged.
    mask.save(wrong, exif=orientation)
    Image.new('L', mask.size, 0).save(masks / '2_left_vessel_mask.png')
    (masks / '3_left_vessel_mask.png').unlink()
    images, accepted, report = audit_kaggle(suite, references, tmp_path / 'qc',
                                           need_x=True, need_p=True)
    assert len(images) == 4
    assert [r['sample_id'] for r in accepted] == ['4_left']
    assert report['statuses'] == {
        'rejected': 1, 'needs_review': 1, 'missing_mask': 1, 'accepted': 1,
    }


def test_manifest_round_trip_rejects_generated_or_changed_files(suite, tmp_path):
    references = _rows(suite, tmp_path)
    suite['mock'] = False
    cache = tmp_path / 'cache'
    images, pairs, _ = audit_kaggle(suite, references, cache, True, True)
    suite['paths'].update(kaggle_input_manifest=str(cache/'images.jsonl'),
                          kaggle_pseudo_manifest=str(cache/'accepted.jsonl'))
    # Old input manifests can contain labeled rows, which are never in the SSL pool.
    write_manifest(cache/'images.jsonl', [*references, *reversed(images)])
    restored, labels, _ = audit_kaggle(suite, references, tmp_path/'again', True, True)
    assert restored == images
    assert [r['pseudo_sha256'] for r in labels] == [r['pseudo_sha256'] for r in pairs]
    write_manifest(cache/'images.jsonl', [dict(images[0], generation_version='Y')])
    with pytest.raises(ValueError, match='Kaggle'):
        audit_kaggle(suite, references, tmp_path/'generated', True, False)
    Path(labels[0]['pseudo_mask_path']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='哈希'):
        audit_kaggle(suite, references, tmp_path/'changed', False, True)
