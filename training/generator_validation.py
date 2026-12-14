"""Fixed-input generation diagnostics, independent of the training RNG."""
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from configuration import fingerprint
from data.fundus_manifest import atomic_json
from data.paired_pseudo import load_sample, build_geometry
from model.ot_bridge.bridge import bridge_state, sample_bridge
from training.evaluation import segmentation_metrics
from training.checkpoints import model_fingerprint


def save_canvas(path, tensor, valid=None):
    array = tensor.detach().float().cpu().numpy().squeeze()
    if valid is not None:
        array = np.where(valid.detach().cpu().numpy().squeeze() > 0, array, -1.)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip((array+1)*127.5, 0, 255).round().astype(np.uint8)).save(path)


def image_metrics(image, batch, evaluator):
    with torch.no_grad():
        probability = evaluator.forward_probability(image)
    valid = batch['valid'].cpu().numpy().squeeze() > 0
    mask = batch['mask'].cpu().numpy().squeeze() > .5
    values = image.detach().float().cpu().numpy().squeeze()
    interior = distance_transform_edt(valid) > max(2, values.shape[0]/32)
    pixels = values[interior] if interior.any() else values[valid]
    metrics = segmentation_metrics(probability.cpu().numpy().squeeze(), mask, valid, .5)
    return dict(dice=metrics['dice'], cldice=metrics['cldice'], recall=metrics['recall'],
                interior_dark_fraction=float((pixels < 8/127.5-1).mean()),
                interior_saturated_fraction=float((pixels > 247/127.5-1).mean()),
                fov_mae_to_source=float(((image-batch['image']).abs()*batch['valid']).sum()/
                                        batch['valid'].sum().clamp_min(1)))


def mean_metrics(rows):
    result = {}
    for key in rows[0]:
        values = [row[key] for row in rows if row[key] is not None]
        result[key] = float(np.mean(values)) if values else None
    return result


def make_plan(pipeline, count, seeds):
    # One condition per subject. These subjects are excluded from subsequent B updates.
    ordered = sorted(pipeline.paired, key=lambda row: fingerprint([pipeline.cfg['seed'], row['subject_id']]))
    selected, subjects = [], set()
    for row in ordered:
        if row['subject_id'] not in subjects:
            selected.append(row)
            subjects.add(row['subject_id'])
        if len(selected) == count:
            break
    cases = []
    for row in selected:
        references = [r for r in pipeline.unlabeled if r['subject_id'] != row['subject_id']
                      and r['image_sha256'] != row['image_sha256'] and r['subject_id'] not in subjects]
        if not references:
            raise ValueError('固定诊断缺少其他受试者参考图')
        offset = int(fingerprint(row['sample_id'])[:8], 16)
        reference_ids = list(dict.fromkeys(references[(offset+i) % len(references)]['sample_id'] for i in range(2)))
        cases.append(dict(sample_id=row['sample_id'], reference_ids=reference_ids,
                          seeds=[pipeline.cfg['synthesis']['seed']+i for i in range(seeds)]))
    return dict(cases=cases, holdout_subjects=sorted(subjects),
                prior_exposure='Historical weights saw these images. Excluded from subsequent B updates.',
                metric_note='Fixed DRIVE teacher is a proxy. Inspect images and overlays independently.')


class GeneratorValidator:
    def __init__(self, pipeline, plan, evaluator, output, evaluator_fingerprint):
        self.pipeline = pipeline
        self.plan = plan
        self.evaluator = evaluator
        self.output = Path(output)
        self.evaluator_fingerprint = evaluator_fingerprint
        self.guidance_teacher = evaluator
        self.rows = {row['sample_id']: row for row in pipeline.rows}

    def __call__(self, stage, step, models, frozen):
        g0 = models['g0'] if stage == 'train-g0' else frozen['g0']
        bridge = models.get('bridge')
        return self.run(g0, bridge, f'{stage}/step_{step:06d}', full=False)

    def run(self, g0, bridge, name, *, full, guidance_teacher=None):
        g0.eval()
        if bridge is not None:
            bridge.eval()
        teacher = self.guidance_teacher if guidance_teacher is None else guidance_teacher
        device = next(g0.parameters()).device
        folder = self.output/name
        folder.mkdir(parents=True, exist_ok=True)
        records, probes = [], []
        diagnostics = self.pipeline.cfg.get('diagnostics', {})
        cases = self.plan['cases'] if full else self.plan['cases'][:diagnostics.get('monitor_samples', 4)]
        for case_index, case in enumerate(cases):
            batch = load_sample(self.rows[case['sample_id']], self.pipeline.size, device)
            references = [('paired', case['sample_id'])]
            references.extend((f'other_{i+1}', sid) for i, sid in enumerate(case['reference_ids']))
            if not full:
                references = references[:2]
            seeds = case['seeds'] if full else case['seeds'][:1]
            for seed in seeds:
                noise = torch.randn(batch['image'].shape, device=device,
                                    generator=torch.Generator(device=device).manual_seed(seed))
                for reference_name, reference_id in references:
                    key = f"{case['sample_id']}/{reference_name}/seed_{seed}"
                    destination = folder/key
                    reference = load_sample(self.rows[reference_id], self.pipeline.size, device, target='unused')['image']
                    with torch.no_grad():
                        x0 = g0(batch['mask'], reference, noise)
                    save_canvas(destination/'real.png', batch['image'])
                    save_canvas(destination/'reference.png', reference)
                    save_canvas(destination/'mask.png', batch['mask']*2-1)
                    save_canvas(destination/'g0.png', x0, batch['valid'])
                    metrics = image_metrics(x0, batch, self.evaluator)
                    records.append(dict(sample_id=case['sample_id'], reference=reference_name,
                                        reference_id=reference_id, seed=seed, variant='g0', metrics=metrics))
                    # Counterfactual P uses the same appearance and noise.
                    if reference_name == 'other_1' and seed == seeds[0]:
                        shifted_mask = torch.zeros_like(batch['mask'])
                        shifted_mask[..., 8:] = batch['mask'][..., :-8]
                        with torch.no_grad():
                            shifted = g0(shifted_mask, reference, noise)
                        save_canvas(destination/'g0_mask_shifted_8px.png', shifted, batch['valid'])
                        atomic_json(destination/'condition_response.json', dict(
                            mean_absolute_change=float(((shifted-x0).abs()*batch['valid']).sum()/
                                                       batch['valid'].sum().clamp_min(1)),
                            instruction='Inspect whether visible vessels follow the shifted P.'))
                    if bridge is None:
                        continue
                    if reference_name == 'other_1':
                        for time in (0., .1, .3, .5, .7, .9, .999):
                            t = x0.new_full((1,), time)
                            state = x0 if time == 0 else bridge_state(
                                x0, batch['image'], t, self.pipeline.cfg['bridge']['reference_variance'], noise)
                            with torch.no_grad():
                                endpoint = bridge.predict_endpoint(state, t, x0, batch['geometry'])
                            error = (endpoint-batch['image']).square()
                            probes.append(dict(time=time, fov_mse=float((error*batch['valid']).sum()/
                                                                     batch['valid'].sum().clamp_min(1))))
                    counts = diagnostics.get('sampling_steps', (10, 25, 50)) if full else (25,)
                    fine_count = math.lcm(*counts)
                    random = torch.Generator(device=device).manual_seed(seed+100000)
                    increments = torch.randn((fine_count, *x0.shape), generator=random, device=device)
                    samplers = (diagnostics.get('samplers', ('euler', 'brownian')) if full else
                                (self.pipeline.cfg['bridge'].get('sampler', 'euler'),))
                    for sampler in samplers:
                        for count in counts:
                            stride = fine_count//count
                            path = increments.reshape(count, stride, *x0.shape).sum(1)/math.sqrt(stride)
                            bridge_cfg = dict(self.pipeline.cfg['bridge'], sampling_steps=count, sampler=sampler)
                            for enabled in ((False, True) if diagnostics.get('compare_gpg', True) else (False,)):
                                gpg_cfg = dict(self.pipeline.cfg['gpg'], enabled=enabled, times=[.4, .9])
                                variant = f'{sampler}_{count}_gpg_{int(enabled)}'
                                capture = count == max(counts) and reference_name == 'other_1' and seed == seeds[0]
                                def observe(k, time, state, endpoint, corrected):
                                    if k in (0, round(.4/((1-bridge_cfg['delta'])/count)),
                                             round(.9/((1-bridge_cfg['delta'])/count)), count):
                                        save_canvas(destination/variant/f'{k:03d}_state.png', state)
                                        save_canvas(destination/variant/f'{k:03d}_endpoint.png', endpoint, batch['valid'])
                                        save_canvas(destination/variant/f'{k:03d}_corrected.png', corrected, batch['valid'])
                                        difference = (corrected-endpoint).abs()/gpg_cfg['max_pixel_change']*2-1
                                        save_canvas(destination/variant/f'{k:03d}_change.png', difference)
                                y, log = sample_bridge(bridge, x0, batch['geometry'], batch['mask'], batch['valid'],
                                    batch['weight'], teacher, bridge_cfg, gpg_cfg, observer=observe if capture else None,
                                    noise_path=path)
                                save_canvas(destination/(variant+'.png'), y, batch['valid'])
                                result = image_metrics(y, batch, self.evaluator)
                                records.append(dict(sample_id=case['sample_id'], reference=reference_name,
                                    reference_id=reference_id, seed=seed, variant=variant, metrics=result, gpg=log))
                    # Save an overlay from the fixed evaluator for the selected final output.
                    with torch.no_grad():
                        prediction = self.evaluator.forward_probability(y).cpu().numpy().squeeze() >= .5
                    rgb = np.repeat(np.clip((y.detach().cpu().numpy().squeeze()+1)*127.5, 0, 255)[..., None], 3, 2)
                    rgb[prediction] = .5*rgb[prediction]+np.array([0, 127.5, 0])
                    Image.fromarray(rgb.astype(np.uint8)).save(destination/'fixed_evaluator_overlay.png')
            print(f'[诊断] {name} {case_index+1}/{len(cases)}', flush=True)
        grouped = {}
        for row in records:
            group = row['variant']+'/'+row['reference']
            grouped.setdefault(group, []).append(row['metrics'])
        baseline_variant = (f'{self.pipeline.cfg["bridge"].get("sampler", "euler")}_25_gpg_0'
                            if bridge is not None else 'g0')
        candidates = [row['metrics'] for row in records
                      if row['variant'] == baseline_variant and row['reference'] != 'paired']
        quality = None
        if candidates:
            metrics = mean_metrics(candidates)
            if metrics['dice'] is not None:
                quality = dict(score=.5*(metrics['dice']+(metrics['cldice'] or 0.))-
                               metrics['interior_dark_fraction']-metrics['interior_saturated_fraction'],
                               metrics=metrics, variant=baseline_variant, samples=len(candidates),
                               evaluator_fingerprint=self.evaluator_fingerprint,
                               undefined_cldice_as_zero=metrics['cldice'] is None,
                               formula='0.5*(Dice+clDice)-interior_dark_fraction-interior_saturated_fraction')
        summary = dict(groups={key: mean_metrics(values) for key, values in grouped.items()},
                       endpoint_time_probes={str(time): float(np.mean([x['fov_mse'] for x in probes if x['time'] == time]))
                                             for time in sorted({x['time'] for x in probes})},
                       evaluator_fingerprint=self.evaluator_fingerprint, plan=self.plan, quality=quality,
                       model_fingerprints=dict(g0=model_fingerprint(g0),
                           bridge=model_fingerprint(bridge) if bridge is not None else None,
                           guidance_teacher=model_fingerprint(teacher)),
                       data_version=self.pipeline.data_version,
                       interpretation='Scores are proxies. Cross-subject MAE also measures appearance differences.')
        atomic_json(folder/'records.json', records)
        atomic_json(folder/'summary.json', summary)
        self.comparison(folder, cases, records)
        return dict(summary=str(folder/'summary.json'), quality=quality, **summary['groups'])

    def comparison(self, folder, cases, records):
        variants = list(dict.fromkeys(row['variant'] for row in records if row['variant'] != 'g0'))
        columns = ['real', 'mask', 'g0']+variants[-2:]
        canvas = Image.new('RGB', (len(columns)*200, len(cases)*220+24), '#171d24')
        draw = ImageDraw.Draw(canvas)
        for index, title in enumerate(columns):
            draw.text((index*200+4, 4), title, fill='white')
        for index, case in enumerate(cases):
            draw.text((4, index*220+26), case['sample_id'], fill='white')
            source = folder/case['sample_id']/'other_1'/f"seed_{case['seeds'][0]}"
            for column, title in enumerate(columns):
                path = source/(title+'.png')
                if path.is_file():
                    with Image.open(path) as image:
                        canvas.paste(image.convert('RGB').resize((196, 196)), (column*200, index*220+44))
        canvas.save(folder/'comparison.jpg', quality=92)
