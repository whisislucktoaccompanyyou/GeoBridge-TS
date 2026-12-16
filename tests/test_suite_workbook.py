"""Check the generated XLSX contents using just the standard library."""
import json
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

from scripts.export_method_suite import main as export
from scripts.run_method_suite import main as run
from training.method_suite import METHODS
from training.suite_workbook import EXPERIMENTS, read_tasks


NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


def sheet(path, index):
    with ZipFile(path) as zf:
        strings = [''.join(item.itertext()) for item in
                   ElementTree.fromstring(zf.read('xl/sharedStrings.xml'))]
        tree = ElementTree.fromstring(zf.read(f'xl/worksheets/sheet{index}.xml'))
    result = {}
    for cell in tree.iter(NS+'c'):
        value = cell.findtext(NS+'v')
        if value is not None:
            result[cell.attrib['r']] = strings[int(value)] if cell.get('t') == 's' else float(value)
    return result


def test_auto_export_and_rebuild_without_training(tmp_path):
    assert set(EXPERIMENTS) == set(METHODS)
    run(['--smoke', '--output-dir', str(tmp_path), '--methods', 'manual_baseline', 'dual_head'])
    root = tmp_path / 'smoke'
    path = root / 'method_suite_results.xlsx'
    rows = sheet(path, 1)
    assert rows['G4'] == '模拟' and rows['B4'] == 'DRIVE · 16 张'
    assert rows['C4'] == 'DRIVE · 4 张' and rows['D4'] == 'STARE-AH · 20 张'
    assert rows['D5'] == 'DRIVE · 20 张'
    assert rows['F4'] == '—' and rows['F6'] == 4
    original = root / 'manual_baseline/drive_to_stare/seed_2026/test/summary.json'
    data = json.loads(original.read_text(encoding='utf-8'))
    assert rows['H4'] == pytest.approx(data['equal_image_mean']['dice'])
    assert rows['T6'] == pytest.approx(100*(rows['H6']-rows['H4']))
    assert rows['V6'] == '—'  # the single-head ablation was not run
    assert 'A83' in sheet(path, 3) and 'A84' not in sheet(path, 3)
    path.unlink()
    export(['--run-dir', str(root)])
    assert sheet(path, 1) == rows
    # A damaged test manifest must not silently produce a new summary.
    (original.parent/'metrics.csv').write_text('sample_id\n', encoding='utf-8')
    with pytest.raises(ValueError, match='逐图记录'):
        export(['--run-dir', str(root)])
    assert sheet(path, 1) == rows


def test_mock_and_real_cannot_be_pooled(tmp_path):
    with pytest.raises(ValueError, match='正式结果和模拟结果'):
        read_tasks(tmp_path, [dict(mock=True), dict(mock=False)])
