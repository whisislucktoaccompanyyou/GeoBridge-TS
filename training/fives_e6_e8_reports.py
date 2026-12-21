"""Native per-image reports. Pair first, average repeats, then resample cases."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from configuration import fingerprint, sha256
from data.fives_e6_e8 import DOMAINS, METHODS, read, unique
from data.fives_four_methods import read_jsonl, save_image
from data.fundus_manifest import atomic_json
from training.fives_e6_e8 import METRICS, means, make_plan
from training.suite_reports import write_csv

UNKNOWN = '未验证'


def bootstrap(values, cfg, groups=None):
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError('缺失或未定义的配对 Dice')
    per_case = matrix.mean(axis=0)
    per_seed = matrix.mean(axis=1)
    if groups is None:
        groups = np.arange(len(per_case))
    _, indices = np.unique(groups, return_inverse=True)
    sums = np.bincount(indices, weights=per_case)
    counts = np.bincount(indices)
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    draws = rng.integers(len(sums), size=(cfg['bootstrap_replicates'], len(sums)))
    lo, hi = np.percentile(sums[draws].sum(axis=1)/counts[draws].sum(axis=1), [2.5, 97.5])
    return dict(mean=float(per_case.mean()), low=float(lo), high=float(hi),
                seed_values=per_seed.tolist(), seed_sd=float(per_seed.std(ddof=1)) if len(per_seed)>1 else None,
                units=len(sums))


def load_scores(path, ids, anomalies):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        records = unique(csv.DictReader(stream))
    if set(ids) != records.keys():
        raise ValueError(f'{path} 缺图或多图 {sorted(set(ids)^records.keys())}')
    rows = []
    for sid in ids:
        row = {}
        for key in METRICS:
            value = records[sid][key]
            if not value:
                if key == 'dice':
                    raise ValueError(f'{path} {sid} Dice 未定义')
                anomalies.append(dict(file=str(path), sample_id=sid, undefined=key))
                row[key] = None
            else:
                row[key] = float(value)
                if not 0 <= row[key] <= 1:
                    raise ValueError(f'{path} {sid} {key} 越界')
        rows.append(row)
    return np.array([r['dice'] for r in rows]), means(rows)


def compare(student, controls, cfg, groups=None):
    student = np.asarray(student)
    absolute = bootstrap(student, cfg, groups)
    result = dict(dice=absolute['mean'], low=absolute['low'], high=absolute['high'],
                  above_target=absolute['mean'] > cfg['absolute_target'],
                  lower_above_target=absolute['low'] > cfg['absolute_target'])
    details = {'student': absolute}
    for name, bound in [('F', -cfg['noninferiority_margin']), ('T', 0.), ('H', 0.), ('H_full', 0.)]:
        other = controls.get(name)
        if other is not None:
            other = np.asarray(other)
            if other.shape != student.shape and not (name == 'T' and other.shape == (1, student.shape[1])):
                raise ValueError('配对比较图像集合不一致')
            stats = bootstrap(student-other, cfg, groups)
        else:
            stats = None
        details[name] = stats
        for key in ('mean', 'low', 'high'):
            result[f'S_minus_{name}_{key}'] = stats[key] if stats else UNKNOWN
        result[f'pass_{name}'] = stats['low'] > bound if stats else UNKNOWN
    flags = [result['pass_F'], result['pass_T']]
    result['joint'] = UNKNOWN if UNKNOWN in flags else all(flags)
    return result, details


def visuals(folder, domain, rows, cases, models):
    chart = Image.new('RGB', (780, 440), 'white')
    pen = ImageDraw.Draw(chart)
    pen.text((48, 8), f'{domain}   native FOV Dice   {"MOCK" if rows[0]["mock"] else ""}', fill='black')
    for i in range(6):
        y = 370-64*i
        pen.line((50, y, 610, y), fill='#dddddd')
        pen.text((15, y-5), f'{i*.2:.1f}', fill='black')
    values = sorted({r['count'] for r in rows if r['count']})
    for i, n in enumerate(values):
        x = 70+i*520/max(1, len(values)-1)
        pen.text((x, 385), str(n), fill='black')
    pen.text((210, 410), 'Human training images', fill='black')
    for i, (method, color) in enumerate(zip((*METHODS, 'H', 'T'), ('#167065','#b95126','#4558bb','#222222','#a24092'))):
        line = [r for r in rows if r['method'] == method]
        if not line:
            continue
        pen.text((635, 65+i*26), method, fill=color)
        points = [(70+values.index(r['count'])*520/max(1, len(values)-1), 370-320*r['dice'])
                  for r in line if r['count']]
        if method == 'T':
            points = [(60, 370-320*line[0]['dice']), (610, 370-320*line[0]['dice'])]
        if len(points) > 1:
            pen.line(points, fill=color, width=2)
        for x, y in points:
            pen.ellipse((x-3,y-3,x+3,y+3), fill=color)
    save_image(folder/f'{domain}_curve.png', chart)
    for case in cases:
        sid = case['sample_id']
        columns = [('RGB', case['image_path']), ('GT', case['gt_mask_path'])]
        columns.extend((name, path/(sid+'.mask.png')) for name, path in models.items())
        sheet = Image.new('RGB', (256*len(columns), 280), 'white')
        for i, (name, path) in enumerate(columns):
            with Image.open(path) as im:
                picture = ImageOps.contain(ImageOps.exif_transpose(im).convert('RGB'), (256,256))
            sheet.paste(picture, (256*i, 24))
            ImageDraw.Draw(sheet).text((256*i+4, 4), name, fill='black')
        save_image(folder/f'{sid}_comparison.png', sheet)


def export(root):
    root = Path(root)
    cfg = read(root/'config.json')
    data = read(root/'data/report.json')
    if fingerprint(cfg) != data['config_hash'] or data['mock'] != cfg['mock']:
        raise ValueError('配置与数据不一致')
    jobs = make_plan(cfg, data)
    full = max(cfg['counts'])
    seeds = cfg['seeds']
    dest = root/('mock_reports' if cfg['mock'] else 'reports')
    dest.mkdir(exist_ok=True)
    teacher = root/'teacher'
    protocol = None
    if (teacher/'evaluation_result.json').is_file():
        meta = read(teacher/'evaluation_result.json')
        if (meta['data_hash'] != data['data_hash'] or meta['mock'] != data['mock']
                or fingerprint(read(teacher/'inference.json')) != meta['inference_hash']):
            raise ValueError('教师指纹或模拟标志不一致')
        protocol = meta['protocol']
    all_rows, anomalies, details, repeats = [], [], {}, []
    for domain in DOMAINS:
        path = data['paths'][domain+'_test']
        if sha256(path) != data['source_hashes'][path]:
            raise ValueError(f'测试清单发生变化 {path}')
        cases = read_jsonl(path)
        ids = list(unique(cases))
        groups = None
        if all(r.get('subject_identity_verified') and r.get('subject_id') for r in cases):
            groups = [r['subject_id'] for r in cases]
        models, matrices, summaries, steps = {}, {}, {}, {}
        records = defaultdict(dict)
        for job in jobs:
            if job['kind'] != 'evaluate':
                continue
            folder = root/'jobs'/job['id']
            if not (folder/'evaluation_result.json').exists():
                continue
            result = read(folder/'evaluation_result.json')
            source = read(root/'jobs'/job['source']/'training_result.json')
            if (result['data_hash'] != data['data_hash'] or result['mock'] != data['mock']
                    or result['job'] != job or result['source_sha256'] != source['selected_sha256']):
                raise ValueError(f'评估结果指纹不一致 {job["id"]}')
            key = (job['method'], job['count'])
            scores, summary = load_scores(folder/domain/'metrics.csv', ids, anomalies)
            records[key][job['seed']] = (scores, summary, source['selected_step'])
            if job['seed'] == seeds[0] and job['count'] in (full, cfg['primary_count']):
                models[f'{key[0]} {key[1]} seed {seeds[0]}'] = folder/domain
        for key, runs in records.items():
            if set(runs) != set(seeds):
                anomalies.append(dict(domain=domain, model=key, missing_seeds=sorted(set(seeds)-runs.keys())))
                continue
            matrices[key] = np.stack([runs[s][0] for s in seeds])
            summaries[key] = means([runs[s][1] for s in seeds])
            steps[key] = [runs[s][2] for s in seeds]
        if protocol:
            models['T '+protocol] = teacher/domain
            label = 'T' if protocol != 'replica' else 'T_replica'
            for method, name in [(label, 'metrics'), (label+'_0.5', 'threshold_05')]:
                path = teacher/domain/(name+'.csv')
                if name != 'metrics' and not path.exists():
                    continue
                scores, summaries[method, 0] = load_scores(path, ids, anomalies)
                matrices[method, 0] = scores[None, :]
        rows = []
        for (method, n), matrix in matrices.items():
            student = method in METHODS
            controls = {}
            if student:
                controls = dict(T=matrices.get(('T', 0)), H=matrices.get(('H', n)),
                                H_full=matrices.get(('H', full)))
                if n < full:
                    controls['F'] = matrices.get((method, full))
            outcomes, stats = compare(matrix, controls, cfg, groups)
            primary = domain == 'fives' and method == cfg['primary_method'] and n == cfg['primary_count']
            row = dict(mock=cfg['mock'], domain=domain, method=method, count=n, primary=primary,
                       evidence='模拟' if cfg['mock'] else protocol if not n else
                                '初筛' if len(seeds)==1 else '重复训练',
                       new=data['counts']['E6'] if student else 0,
                       old=data['counts']['E7']-data['counts']['E6'] if method=='E7' else 0,
                       pretrain=cfg['pretrain_steps'] if student else 0,
                       finetune=cfg['finetune_steps'] if n else 0, selected_steps=steps.get((method,n), []),
                       train_saving=1-n/full if n else None,
                       total_saving=1-(n+cfg['val_count'])/(full+cfg['val_count']) if n else None,
                       **summaries[method, n])
            row.update(outcomes)
            rows.append(row)
            details[f'{domain}_{method}_{n}'] = stats
            for i, values in enumerate(matrix):
                repeats.append(dict(mock=cfg['mock'], domain=domain, method=method, count=n, seed=seeds[i] if n else None,
                                    dice=float(values.mean()), **{k: v['seed_values'][i] if v else UNKNOWN
                                    for k,v in stats.items() if k != 'student'}))
        if rows:
            visuals(dest, domain, rows, cases[:cfg['case_count']], models)
            write_csv(dest/(domain+'.csv'), rows)
            all_rows.extend(rows)
    write_csv(dest/'summary.csv', all_rows)
    write_csv(dest/'per_seed.csv', repeats)
    minimum = {}
    for domain in DOMAINS:
        for method in METHODS:
            passed = [r['count'] for r in all_rows if r['domain'] == domain and
                      r['method'] == method and r['joint'] is True]
            minimum[f'{domain}_{method}'] = min(passed, default=UNKNOWN)
    atomic_json(dest/'results.json', dict(mock=cfg['mock'], rows=all_rows, intervals=details,
                minimum_exploratory_joint=minimum, anomalies=anomalies, seeds=seeds,
                teacher=protocol or UNKNOWN, provenance=cfg['pseudo_provenance'],
                interpretation='病例抽样区间，单种子仅作初筛。选中第 0 步表示未采用微调更新。'))
    return dest
