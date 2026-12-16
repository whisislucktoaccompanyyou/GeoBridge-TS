import os
import random
from pathlib import Path
import numpy as np
import torch
from configuration import fingerprint, public_config, sha256, config_version, checkpoint_config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state(device=None):
    if device is not None:
        device = torch.device(device)
        # Per-task checkpoints remain portable across CUDA_VISIBLE_DEVICES mappings.
        cuda = [torch.cuda.get_rng_state(device)] if device.type == 'cuda' else []
    else:
        cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=cuda)


def restore_rng(state, device=None):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if device is not None:
        if state['cuda'] and torch.device(device).type == 'cuda':
            torch.cuda.set_rng_state(state['cuda'][0].cpu(), device)
    elif state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def model_fingerprint(model):
    return state_fingerprint(model.state_dict())


def state_fingerprint(state):
    import hashlib
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def import_weights(path, models, cfg, data_version, stage):
    """Explicit warm start. Optimizer, sampler and step counters start afresh."""
    source = torch.load(path, map_location='cpu', weights_only=False)
    if source['stage'] != stage or source['mock'] != cfg.get('mock', False):
        raise ValueError('导入权重的阶段或模拟标志不匹配')
    if source['data_version'] != data_version:
        raise ValueError('导入权重的数据版本不匹配')
    if source['config']['model'] != cfg['model'] or source['config']['data'] != cfg['data']:
        raise ValueError('导入权重要求相同模型结构、扩散配置和数据变换')
    for name, model in models.items():
        weights = source['models'][name]
        if state_fingerprint(weights) != source['model_fingerprints'][name]:
            raise ValueError('导入权重指纹损坏')
        if name == 'discriminator':
            key = 'model.0.weight' if 'model.0.weight' in weights else 'net.0.weight'
            target = model.state_dict()
            if key in weights and weights[key].shape[1] == 1 and target[key].shape[1] == 2:
                weights = dict(weights)
                expanded = torch.zeros_like(target[key])
                expanded[:, :1] = weights[key]
                weights[key] = expanded
        model.load_state_dict(weights, strict=True)
    return dict(path=str(Path(path).resolve()), sha256=sha256(path), source_step=source['step'],
                mode='weights_only', optimizer_reset=True)


def save_checkpoint(path, stage, step, models, optimizers, schedulers, scaler, samplers, cfg, data_version, dependencies, ema_steps=0, best_score=None, round_info=None, generator_selection=None):
    state = dict(format_version=1, stage=stage, step=step, mock=cfg.get('mock', False),
                 config=public_config(cfg), config_version=config_version(cfg),
                 data_version=data_version, dependencies=dependencies, rng=rng_state(),
                 models={k: m.state_dict() for k, m in models.items()},
                 model_fingerprints={k: model_fingerprint(m) for k, m in models.items()},
                 optimizers={k: o.state_dict() for k, o in optimizers.items()},
                 schedulers={k: s.state_dict() for k, s in schedulers.items()},
                 scaler=scaler.state_dict(), samplers={k: s.state_dict() for k, s in samplers.items()},
                 ema_steps=ema_steps, best_score=best_score, generation_seed=cfg['synthesis']['seed'],
                 round_info=round_info, generator_selection=generator_selection)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)


def retain_generator_checkpoint(path, selection=None):
    """Keep full training states. Atomic last-file replacement preserves hard links."""
    path = Path(path)
    state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    prefix = {'train-g0': 'g0', 'train-bridge': 'bridge'}[state['stage']]
    snapshot = path.with_name(f'{prefix}_step_{state["step"]:06d}.pt')
    if snapshot.exists():
        # Torch serialization can change storage identities after an exact replay.
        # Preserve the original archive when its full numerical training state agrees.
        if not os.path.samefile(snapshot, path) and not same_training_state(
                torch.load(snapshot, map_location='cpu', weights_only=False, mmap=True), state):
            raise ValueError(f'历史检查点与当前同一步状态不同: {snapshot}')
    else:
        os.link(path, snapshot)
    if selection is None:
        return
    best_snapshot = path.with_name(f'{prefix}_step_{selection["step"]:06d}.pt')
    if not best_snapshot.is_file():
        raise FileNotFoundError(f'缺少候选检查点: {best_snapshot}')
    alias = path.with_name(f'{prefix}_best.pt')
    temporary = alias.with_name(alias.name+'.link.tmp')
    temporary.unlink(missing_ok=True)
    os.link(best_snapshot, temporary)
    os.replace(temporary, alias)
    from data.fundus_manifest import atomic_json
    atomic_json(path.with_name(f'{prefix}_selection.json'), dict(selection,
        checkpoint=str(best_snapshot), alias=str(alias),
        interpretation='Proxy-ranked candidate. Inspect natural appearance and vessel alignment.'))


def same_training_state(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return left.dtype == right.dtype and np.array_equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_training_state(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(same_training_state(a, b) for a, b in zip(left, right))
    return left == right


def read_checkpoint(path, cfg, data_version=None, stage=None, dependencies=None):
    if not Path(path).is_file():
        raise FileNotFoundError(f'缺少依赖检查点: {path}')
    # Only trust checkpoints produced locally/by a trusted training run.
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state['config_version'] != config_version(state['config']):
        raise ValueError('检查点配置指纹损坏')
    if state['mock'] != cfg.get('mock', False):
        raise ValueError('模拟与正式检查点禁止混用')
    if checkpoint_config(state['config'], state['stage']) != checkpoint_config(cfg, state['stage']):
        raise ValueError('阶段训练配置变化；请在新运行目录显式导入兼容权重')
    if data_version is not None and state['data_version'] != data_version:
        raise ValueError('数据指纹变化，禁止恢复旧训练状态')
    if stage and state['stage'] != stage:
        raise ValueError('检查点训练阶段不匹配')
    if dependencies is not None and state['dependencies'] != dependencies:
        raise ValueError('上游模型/缓存指纹变化，禁止恢复')
    return state


def restore_training(state, models, optimizers, schedulers, scaler, samplers):
    for k, m in models.items():
        m.load_state_dict(state['models'][k], strict=True)
        if model_fingerprint(m) != state['model_fingerprints'][k]:
            raise ValueError('模型指纹损坏')
    for k, o in optimizers.items():
        o.load_state_dict(state['optimizers'][k])
    for k, s in schedulers.items():
        s.load_state_dict(state['schedulers'][k])
    scaler.load_state_dict(state['scaler'])
    for k, s in samplers.items():
        s.load_state_dict(state['samplers'][k])
    restore_rng(state['rng'])


def load_model(state, name, model):
    model.load_state_dict(state['models'][name], strict=True)
    if model_fingerprint(model) != state['model_fingerprints'][name]:
        raise ValueError('依赖模型指纹损坏')
    return model
