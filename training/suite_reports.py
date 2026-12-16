"""Artifacts and direction/seed-matched comparisons for the RGB suite."""
import csv
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from configuration import fingerprint


def write_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def save_curve(root, rows):
    write_csv(root / 'training_curve.csv', rows)
    # Separate scales for epoch losses and source Dice. Pretraining has no validation.
    image = Image.new('RGB', (900, 480), 'white')
    draw = ImageDraw.Draw(image)
    try:
        draw.font = ImageFont.load_default(size=14)
    except TypeError:  # Pillow 10.0 supports only the fixed-size default font.
        draw.font = ImageFont.load_default()
    phases = list(dict.fromkeys(row['phase'] for row in rows))
    labels = []
    for phase in phases:
        count = sum(row['phase'] == phase for row in rows)
        labels.append(f"{phase} ({count} epoch{'s' if count > 1 else ''})")
    draw.text((65, 449), '  >  '.join(labels), fill='#34495e')
    for i, (key, title, color) in enumerate([
            ('loss', 'Training loss', '#13658b'), ('source_val_dice', 'Source validation Dice', '#108359')]):
        y = i*215 + 36
        maximum = max(.01, max(row[key] or 0 for row in rows)) if i == 0 else 1.
        draw.text((65, y-26), title, fill='black')
        draw.rectangle((65, y, 870, y+145), outline='#bcc6cf')
        draw.text((5, y), f'{maximum:.4f}', fill='black')
        draw.text((40, y+135), '0', fill='black')
        points = []
        for j, row in enumerate(rows):
            x = 65 + (j+.5)*805/len(rows)
            if not j or rows[j-1]['phase'] != row['phase']:
                boundary = 65 + j*805/len(rows)
                draw.line((boundary, y, boundary, y+145), fill='#d4dbe1')
                points = []
            if j == 0 or j == len(rows)-1 or (len(rows) > 8 and (j+1) % (len(rows)//5) == 0
                                              and j < len(rows)-2):
                draw.text((x, y+152), str(j+1), anchor='mt', fill='black')
            if row[key] is None:
                continue
            point = (x, y+145*(1-row[key]/maximum))
            if points:
                draw.line((points[-1], point), fill=color, width=2)
            draw.ellipse((x-2, point[1]-2, x+2, point[1]+2), fill=color)
            points.append(point)
        draw.text((870, y-26), 'Epoch across stages', anchor='rt', fill='#34495e')
    image.save(root / 'training_curve.png')


def summarize(output_dir):
    root = Path(output_dir)
    results = []
    for path in sorted(root.glob('*/*/seed_*/test/summary.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        key = (data['direction'], data['seed'], data['comparison_id'],
               fingerprint(data['test_label_hashes']))
        results.append((key, data))
    scores = {(key, d['method']): d for key, d in results}
    rows = []
    for key, d in results:
        method = d['method']
        means = d['equal_image_mean']
        def delta(other):
            reference = scores.get((key, other))
            if not reference:
                return None
            if other != 'manual_baseline' and d.get('matched_input') != reference.get('matched_input'):
                return None
            base = reference['equal_image_mean']['dice']
            return None if base is None or means['dice'] is None else means['dice']-base

        manual = dict(patch_rsf='patch_unet', wnet_gamma='wnet_no_gamma',
                      style_kaggle='style_off', structure_aux='structure_off').get(method, 'manual_baseline')
        rows.append(dict(method=method, direction=d['direction'], dataset=d['direction'].split('_to_')[1],
                         seed=d['seed'], mock=d['mock'], threshold=d['threshold'], n=d['total_samples'],
                         student_step=d['student_step'], source_val_dice=d['source_val_dice'],
                         **means, dice_over_070=d['dice_over_070'],
                         delta_manual=delta('manual_baseline'), matched_manual=manual,
                         delta_matched_manual=delta(manual), control=d['control'],
                         delta_control=delta(d['control']),
                         **{f'n_{name}': count for name, count in d['defined_samples'].items()}))
    write_csv(root / 'dataset_summary.csv', rows)
    return rows
