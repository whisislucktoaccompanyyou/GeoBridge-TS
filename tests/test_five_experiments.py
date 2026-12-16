import csv
import numpy as np
from openpyxl import load_workbook
from five import common as c
from five import scheduler as s
from five import report as r
from five.train import schedule
from training.evaluation import segmentation_metrics


def test_split_and_sampler():
    labels = {
        d + str(i): {"subject_id": d + str(i)}
        for d in ("drive_", "stare_")
        for i in range(20)
    }
    a = c.splits(labels)
    assert len(a["E3_fold0"]["train"]) == 24 and len(a["E4"]["train"]) == 16
    assert a["E4"]["val"] == a["E3_fold0"]["test"][:4]
    assert all(k.startswith("stare") for k in a["E4"]["test"])
    assert all(k.startswith("drive") for k in a["E5"]["test"])
    assert sorted(schedule(7714, 7714, 2026)) == list(range(7714))


def test_dispatch():
    assert s.next_job(set(), [], set(), "0-A") == "G0"
    assert s.next_job(set(), ["G0"], set(), "0-B") == "E1"
    assert s.next_job(set(), ["G0", "E1"], set(), "1-C") == c.WARM[0]
    assert s.next_job({"G0"}, ["E1"], set(), "0-A") == "Bridge"
    assert not s.gpu1_ready({"1": dict(temp=85, throttle=True, free=28000, util=20)})
    for slots in (2, 3):
        done = set()
        while True:
            j = s.next_job(done, [], set(), "0-A")
            if not j:
                break
            assert set(s.REQUIRES.get(j, [])) <= done
            done.add(j)
        assert done == set(c.JOBS)
        assert s.estimates({j: dict(done=c.budget(j)) for j in done}, slots) == (0, 1)


def test_report(tmp_path, monkeypatch):
    # A self-contained export fixture. Never read official test predictions.
    for mod in (c, r):
        monkeypatch.setattr(c, "ROOT", tmp_path)
        monkeypatch.setattr(mod, "DATA", tmp_path / "data")
        monkeypatch.setattr(mod, "OUT", tmp_path / "out")
    labels = {
        d + str(i): {"subject_id": d + str(i)}
        for d in ("drive_", "stare_")
        for i in range(20)
    }
    c.atomic_json(c.DATA / "labels.json", labels)
    m = np.array([[1, 1], [0, 0]])
    p = np.array([[0.8, 0.9], [0.1, 0.2]])
    valid = np.ones_like(m)
    metrics = r.metrics(segmentation_metrics(p, m, valid, 0.5), p, m, valid)
    assert all(metrics[k] == 1 for k in r.METRICS)
    items = []
    for j, split in c.splits(labels).items():
        for sid in split["test"]:
            items.append(
                dict(
                    experiment=j[:2],
                    dataset=r.DOMAINS[int(sid.startswith("stare"))],
                    sample_id=sid,
                    fold=int(j[-1]) if j.startswith("E3") else "—",
                    seed=2026,
                    **metrics,
                    note="",
                    panel="x.png",
                )
            )
    items[0]["precision"] = None
    c.write_manifest(c.OUT / "records.jsonl", items)
    c.atomic_json(
        c.folder("evaluate") / "complete.json",
        dict(sha=c.sha256(c.OUT / "records.jsonl")),
    )
    r.export()
    summary = list(csv.DictReader((c.OUT / "summary.csv").open(encoding="utf-8-sig")))
    assert len(summary) == 8 and summary[0]["precision_n"] == "19"
    wb = load_workbook(c.OUT / "五组实验结果.xlsx")
    assert wb["逐图记录"]["C164"].value and wb["E2减E1"].max_row == 41
    assert "AVERAGE" in wb["结果汇总"]["D5"].value
