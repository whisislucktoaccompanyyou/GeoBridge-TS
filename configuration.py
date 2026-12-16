"""Config paths are anchored to the config file, never the shell working directory."""
import copy
import hashlib
import json
from pathlib import Path
import tomllib


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def sanitized(value):
    if isinstance(value, dict):
        def private(k):
            name = k.lower()
            return name in ('api_key', 'authorization', 'token', 'password') or name.endswith(('_secret', '_token'))
        return {k: ('[REDACTED]' if private(k) else sanitized(v))
                for k, v in value.items() if not k.startswith('_')}
    if isinstance(value, list):
        return [sanitized(v) for v in value]
    return value


def load_config(path):
    path = Path(path).resolve()
    with path.open('rb') as f:
        cfg = tomllib.load(f)
    cfg['_config_path'] = str(path)
    for key, value in cfg['paths'].items():
        if value:
            p = Path(value).expanduser()
            cfg['paths'][key] = str((path.parent / p).resolve())
    for section in ('sources', 'inference'):
        for key, value in cfg.get(section, {}).items():
            if value:
                cfg[section][key] = str((path.parent / Path(value).expanduser()).resolve())
    # Credentials and endpoint come only from the explicitly selected TOML.
    validate_local(cfg)
    return cfg


def validate_local(c):
    if c.get('synthesis', {}).get('generator', 'bridge') not in ('bridge', 'g0'):
        raise ValueError('合成生成器需要 bridge 或 g0')
    if c['data']['image_size'] < 16 or c['data']['image_size'] % 8:
        raise ValueError('data.image_size 必须 >=16 且可被8整除')
    if c['training']['batch_size'] != 1 or c['training']['num_workers'] != 0:
        raise ValueError('首版仅支持 batch_size=1 / num_workers=0，以保证同步采样恢复')
    b, g = c['bridge'], c['gpg']
    if b['reference_variance'] <= 0 or not 0 < b['delta'] < 0.5:
        raise ValueError('reference_variance>0 且 0<delta<0.5')
    if min(b['source_candidates'], b['target_candidates']) < 2:
        raise ValueError('每个条件至少2×2候选')
    if b['sampling_steps'] < 1 or b['sinkhorn_tolerance'] <= 0 or b['sinkhorn_max_iterations'] < 1:
        raise ValueError('无效的桥步数或 Sinkhorn 参数')
    if g['prox_weight'] <= 0 or g['every'] < 1 or g['iterations'] < 1 or g['learning_rate'] <= 0 or g['max_pixel_change'] <= 0:
        raise ValueError('无效的 GPG 参数')
    if not 0 <= c['training']['ema_decay'] < 1 or c['training']['weak_predictions'] < 2:
        raise ValueError('无效的 EMA 或弱增强次数')
    if c['model']['backend'] not in ('legacy', 'tiny'):
        raise ValueError('model.backend 仅支持 legacy/tiny')
    if not c.get('mock', False) and c['model']['backend'] == 'tiny':
        raise ValueError('tiny 网络只允许显式 mock=true 的功能测试')
    if c['data']['allow_mock'] and not c.get('mock', False):
        raise ValueError('allow_mock只能与mock=true同时启用')
    model = c['model']
    if model['backend'] == 'legacy':
        if model['inner_channels'] % 32 or c['data']['image_size'] % (2**(len(model['channel_mults'])-1)):
            raise ValueError('原UNet要求inner_channels为32倍数且画布可被下采样倍率整除')
    if model['bridge_channels'] < 2 or model['bridge_channels'] % 2 or not model['bridge_mults'] or min(model['bridge_mults']) < 1:
        raise ValueError('桥基础通道必须为正偶数、倍率为正')
    if c['data']['image_size'] < 2**len(model['bridge_mults']):
        raise ValueError('画布过小，无法容纳配置的桥下采样层数')
    train = c['training']
    if min(train['checkpoint_every'], train['validate_every'], train['gradient_clip']) <= 0:
        raise ValueError('检查点/验证频率与梯度裁剪必须为正')
    if any(train[k] <= 0 for k in ('g0_lr', 'discriminator_lr', 'warmup_lr', 'bridge_lr', 'student_lr')):
        raise ValueError('学习率必须为正')
    if not .5 <= train['confidence_threshold'] <= 1 or train['uncertainty_threshold'] < 0:
        raise ValueError('不确定性/置信度阈值无效')
    if train.get('generator_reference_policy', 'paired') not in ('paired', 'different_training_subject'):
        raise ValueError('生成训练参考策略无效')
    if not 0 <= train.get('bridge_background_weight', 1.) <= 1:
        raise ValueError('桥背景权重必须在[0,1]')
    if train.get('teacher_initialization', 'last') not in ('last', 'best'):
        raise ValueError('教师初始化需要 last 或 best')
    if b.get('sampler', 'euler') not in ('euler', 'brownian'):
        raise ValueError('桥采样器需要 euler 或 brownian')
    if 'times' in g and any(not 0 <= value < 1 for value in g['times']):
        raise ValueError('GPG 时间必须在[0,1)')
    if train.get('generator_checkpoint_policy', 'last') not in ('last', 'proxy_best'):
        raise ValueError('生成权重选择需要 last 或 proxy_best')
    if train.get('gradient_diagnostics_every', 0) < 0:
        raise ValueError('梯度诊断频率必须非负')
    diagnostics = c.get('diagnostics', {})
    if diagnostics.get('monitor_samples', 4) < 1:
        raise ValueError('诊断样本数必须为正')
    if any(value < 1 for value in diagnostics.get('sampling_steps', [25])):
        raise ValueError('诊断采样步数必须为正')


def public_config(cfg):
    result = sanitized(copy.deepcopy(cfg))
    # Secret URL query/userinfo are rejected before any network operation.
    return result


def scientific_config(cfg):
    """Manual release gates/inference destinations do not change learned data or models."""
    result = public_config(cfg)
    result.get('synthesis', {}).pop('quality_approved', None)
    result.pop('inference', None)
    return result


def config_version(cfg):
    return fingerprint(scientific_config(cfg))


BUDGET_KEYS = ('g0_steps', 'warmup_steps', 'bridge_steps', 'student_steps')


def execution_config(cfg):
    """A run may extend budgets without changing its numerical experiment."""
    result = scientific_config(cfg)
    for key in BUDGET_KEYS + ('checkpoint_every', 'validate_every', 'device'):
        result['training'].pop(key, None)
    return result


def checkpoint_config(cfg, stage):
    """Compare the inputs to one learned stage, including legacy defaults."""
    model = copy.deepcopy(cfg['model'])
    segmentation = stage in ('warmup-student', 'init-teacher', 'train-student-teacher')
    for key in ('bridge_channels', 'bridge_mults'):
        if stage != 'train-bridge':
            model.pop(key, None)
    if segmentation:
        for key in ('diffusion_steps', 'beta_start', 'beta_end', 'g0_timestep'):
            model.pop(key, None)
    keys = {
        'train-g0': ('g0_lr', 'discriminator_lr', 'g0_reconstruction_weight',
                     'g0_adversarial_weight', 'g0_denoising_weight'),
        'warmup-student': ('warmup_lr', 'lambda_a'),
        'train-bridge': ('bridge_lr',),
        'train-student-teacher': ('student_lr', 'lambda_a', 'lambda_c', 'lambda_u',
                                 'u_ramp_steps', 'ema_decay', 'weak_predictions',
                                 'confidence_threshold', 'uncertainty_threshold'),
        'init-teacher': (),
    }[stage]
    training = {key: cfg['training'][key] for key in keys}
    if stage != 'init-teacher':
        for key in ('batch_size', 'num_workers', 'amp', 'gradient_clip'):
            training[key] = cfg['training'][key]
    if stage in ('train-g0', 'train-bridge'):
        training['generator_reference_policy'] = cfg['training'].get('generator_reference_policy', 'paired')
        training['generator_holdout_subjects'] = cfg['training'].get('generator_holdout_subjects', [])
    if stage == 'train-g0':
        training['conditional_discriminator'] = cfg['training'].get('conditional_discriminator', False)
    if stage == 'train-bridge':
        training['bridge_background_weight'] = cfg['training'].get('bridge_background_weight', 1.)
    result = dict(model=model, data=cfg['data'], seed=cfg['seed'], training=training,
                  mock=cfg.get('mock', False))
    if stage == 'train-bridge':
        result['bridge'] = {key: value for key, value in cfg['bridge'].items()
                            if key not in ('sampling_steps', 'sampler')}
    return result


def generation_config(cfg):
    result = dict(model=cfg['model'], data=cfg['data'], bridge=cfg['bridge'], gpg=cfg['gpg'],
                seed=cfg['synthesis']['seed'], reference_policy=cfg['synthesis']['reference_policy'],
                mock=cfg.get('mock', False))
    if cfg['synthesis'].get('generator', 'bridge') == 'g0':
        result['generator'] = 'g0'
    return result
