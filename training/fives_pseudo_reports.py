"""E9 native metrics, historical manual-finetune deltas and training-pool fit."""
import csv
import math

import xlsxwriter

from data.fives_e6_e8 import DOMAINS, read
from data.fundus_manifest import atomic_json
from training.suite_evaluation import METRICS
from training.suite_reports import write_csv


def history_scores(history, cfg, data, seed, method, count):
    sid = f'{seed}_{method}_{count}'
    test = history/'jobs'/('evaluate_'+sid)/'evaluation_result.json'
    train = history/'jobs'/sid/'training_result.json'
    if test.exists() and train.exists():
        result, source = read(test), read(train)
        if (result['data_hash'] != data['data_hash'] or source['data_hash'] != data['data_hash']
                or result['mock'] != cfg['mock'] or result['job']['source'] != sid
                or source['job']['id'] != sid or source['job']['kind'] != 'finetune'
                or source['initialization']['source'] != f'{seed}_{method}_pretrain'
                or result['source_sha256'] != source['selected_sha256']):
            raise ValueError(f'历史微调评估记录不匹配 {sid}')
        return ([result['metrics'][d]['dice'] for d in DOMAINS], source['selected_step'],
                str(test), source['initialization'].get('sha256'))
    # Some archived runs retain the verified per-seed report but not individual jobs.
    table = history/('mock_reports' if cfg['mock'] else 'reports')/'per_seed.csv'
    scores = {}
    if table.exists():
        with table.open(encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                if (r['seed'] == str(seed) and r['method'] == method and r['count'] == str(count)
                        and r['mock'] == str(cfg['mock'])):
                    if r['domain'] in scores:
                        raise ValueError(f'重复历史行 {sid}')
                    v = float(r['dice'])
                    if not math.isfinite(v) or not 0 <= v <= 1:
                        raise ValueError(f'历史 Dice 无效 {sid}')
                    scores[r['domain']] = v
    return [scores.get(d) for d in DOMAINS], None, str(table) if scores else '未找到历史结果', None


def export(root, history, results, cfg, data):
    stem = ('模拟_' if cfg['mock'] else '')+'实验九结果汇总'
    tmp = root/(stem+'.tmp.xlsx')
    book = xlsxwriter.Workbook(tmp, {'strings_to_urls': False, 'strings_to_formulas': False})
    head = book.add_format(dict(bg_color='#105D65', font_color='white', bold=True, text_wrap=True,
                                valign='vcenter', align='center'))
    num = book.add_format(dict(num_format='0.0000'))
    pos = book.add_format(dict(bg_color='#D9F1E6', font_color='#075E43'))

    def sheet(name, headers, rows, widths):
        ws = book.add_worksheet(name)
        ws.freeze_panes(1, 1)
        ws.set_row(0, 34)
        ws.write_row(0, 0, headers, head)
        for c, width in enumerate(widths):
            ws.set_column(c, c, width)
        for i, row in enumerate(rows, 1):
            for j, value in enumerate(row):
                ws.write(i, j, '缺失/未定义' if value is None else value,
                         num if isinstance(value, float) else None)
        ws.autofilter(0, 0, len(rows), len(headers)-1)
        return ws

    summary, comparisons, detail, fits, provenance, all_metrics = [], [], [], [], [], []
    for result in results:
        name, src, m = result['name'], result['source'], result['metrics']
        step = src['step']
        k = m['kaggle']
        label = name + (' 普通' if name == 'E9-A' else ' 结构辅助')
        real = [m[d]['dice'] for d in DOMAINS]
        summary.append([label, k['total'], 0, step, k['canvas_dice'], k['dice'], *real])
        provenance.append([label, src['method'], src['seed'], step, src['path'], src['sha256'],
                           src['data_hash'], src['mock']])
        if step == cfg['pretrain_steps']:
            comparisons.append([label, 0, *real, 0, 0, 0, 0, src['path'], '固定末步基准'])
            for n in cfg['counts']:
                after, chosen, path, digest = history_scores(history, cfg, data, src['seed'], src['method'], n)
                match = '同一文件' if digest == src['sha256'] else (
                    '文件哈希不同，仅供参考' if digest else '无法核实，仅供参考')
                delta = [(v-b)*100 if v is not None and b is not None else None for v, b in zip(after, real)]
                comparisons.append([src['method'], n, *after, *delta, chosen, path, match])
        for domain, stats in m.items():
            for prefix in (['canvas_', ''] if domain == 'kaggle' else ['']):
                row = dict(method=name, step=step, dataset=domain, scale='canvas' if prefix else 'native',
                           n=stats['total'], **{key: stats[prefix+key] for key in METRICS})
                detail.append(list(row.values()))
                all_metrics.append(row)
        with (root/name/str(step)/'kaggle/metrics.csv').open(encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                fits.append([name, step, r['sample_id'], *[float(r[q]) if r[q] else None
                             for q in ('canvas_dice', 'dice', 'iou', 'precision', 'recall', 'cldice')]])
    sheet('纯伪标签结果', ['学生', '伪标签量', '人工训练量', '预训练步', 'Kaggle训练集伪标签拟合Dice（画布）',
          'Kaggle拟合Dice（原图）', 'FIVES Dice', 'DRIVE Dice', 'STARE-AH Dice'],
          summary, [23, 13, 15, 13, 28, 24, 17, 17, 18])
    ws = sheet('人工微调前后', ['实验', '人工训练量', 'FIVES', 'DRIVE', 'STARE-AH', 'FIVES 提升(百分点)',
               'DRIVE 提升(百分点)', 'STARE 提升(百分点)', '微调选中步', '记录来源', '微调起点与 E9 权重'],
               comparisons, [24, 16, 16, 16, 16, 19, 19, 19, 16, 75, 30])
    if comparisons:
        ws.conditional_format(1, 5, len(comparisons), 7, dict(type='cell', criteria='>', value=0, format=pos))
    sheet('完整指标', ['实验', '预训练步', '数据集', '坐标', '图片数', *METRICS],
          detail, [14, 13, 13, 13, 10]+[16]*10)
    sheet('Kaggle训练拟合', ['实验', '步数', '图像 ID', '画布 Dice', '原图 Dice', 'IoU', 'Precision',
          'Recall', 'clDice'], fits, [13, 12, 34]+[16]*6)
    sheet('预训练来源', ['实验', '预训练方法', '种子', '固定步数', '权重路径', '权重 SHA256', '数据指纹', '模拟'],
          provenance, [22, 18, 10, 12, 82, 68, 68, 12])
    book.close()
    tmp.replace(root/(stem+'.xlsx'))
    write_csv(root/'all_metrics.csv', all_metrics)
    atomic_json(root/'results.json', results)
