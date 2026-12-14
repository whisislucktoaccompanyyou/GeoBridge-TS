import pytest

from data.local_fundus import kaggle_images
from scripts.run_kaggle_feedback import Progress


def test_eight_parts_accept_actual_mask_directory_names_and_missing_masks(tmp_path):
    parts = [f'part_{index:02d}' for index in range(1, 9)]
    for index, part in enumerate(parts, 1):
        photos = tmp_path/part
        photos.mkdir()
        (photos/f'{index}_left.jpeg').touch()
        suffix = '_分割_' if index in (5, 7, 8) else '_分割'
        masks = tmp_path/(part+suffix)
        masks.mkdir()
        if index != 2:
            (masks/f'{index}_left_vessel_mask.png').touch()
    rows = kaggle_images(tmp_path, parts)
    assert len(rows) == 8
    assert sum(mask.is_file() for _, mask in rows) == 7
    assert len(kaggle_images(tmp_path)) == 3
    with pytest.raises(ValueError, match='重复'):
        kaggle_images(tmp_path, parts+['part_01'])


def test_eta_excludes_time_spent_reusing_synthetic_cache(monkeypatch):
    from scripts import run_kaggle_feedback as entry
    tick = [0.]
    monkeypatch.setattr(entry.time, 'monotonic', lambda: tick[0])
    events = []
    progress = Progress([('合成第 1 轮', (105, 3.)), ('合成第 2 轮', (10, 3.))],
                        on_update=events.append)
    advance = progress.report('合成第 1 轮')
    for done in range(1, 101):
        tick[0] += 1
        advance(done, 105, reused=True)
    for done in range(101, 106):
        tick[0] += 2
        advance(done, 105)
    assert progress.rates['合成第 1 轮'] == pytest.approx(2.)
    assert events[-1]['remaining_seconds'] == 20
    assert events[-1]['percent'] == 100.
