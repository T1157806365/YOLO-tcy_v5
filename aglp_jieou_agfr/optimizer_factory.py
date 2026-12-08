"""AGLP optimizer selection. Legacy YAML and SGD checkpoints remain compatible."""
import math
from collections.abc import Mapping
import torch


def number(value, name, minimum=0., maximum=None, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a YAML number')
    v = float(value)
    if not math.isfinite(v) or v < minimum or (positive and v <= 0.) or (maximum is not None and v >= maximum):
        raise ValueError(f'Invalid {name}: {value}')
    return v


def settings(tc):
    name = tc.get('optimizer', 'SGD')
    if not isinstance(name, str) or name.strip().lower() not in ('sgd', 'adamw'):
        raise ValueError('train.optimizer must be SGD or AdamW')
    name = name.strip().lower()
    if name == 'sgd':
        return dict(name=name, lr=number(tc['lr0'], 'train.lr0', positive=True),
                    momentum=number(tc['momentum'], 'train.momentum', positive=True, maximum=1.),
                    weight_decay=number(tc['weight_decay'], 'train.weight_decay'), nesterov=True)
    a = tc.get('adamw', {})
    if not isinstance(a, Mapping):
        raise ValueError('train.adamw must be a mapping')
    betas = a.get('betas', [0.9, 0.999])
    if not isinstance(betas, (list, tuple)) or len(betas) != 2:
        raise ValueError('train.adamw.betas must contain two numbers')
    return dict(name=name, lr=number(a.get('lr0', .0005), 'train.adamw.lr0', positive=True),
                weight_decay=number(a.get('weight_decay', .01), 'train.adamw.weight_decay'),
                betas=tuple(number(v, 'train.adamw.betas', maximum=1.) for v in betas),
                eps=number(a.get('eps', 1e-8), 'train.adamw.eps', positive=True))


def build_optimizer(net, tc):
    s = settings(tc)
    if s['name'] == 'sgd':
        # Exactly the original AGLP SGD path (including parameter order).
        return torch.optim.SGD(net.parameters(), lr=s['lr'], momentum=s['momentum'],
                               weight_decay=s['weight_decay'], nesterov=True)
    decay, no_decay = [], []
    for name, p in net.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 or name.endswith('.bias') else decay).append(p)
    groups = []
    if decay:
        groups.append({'params': decay, 'weight_decay': s['weight_decay']})
    if no_decay:
        groups.append({'params': no_decay, 'weight_decay': 0.})
    if not groups:
        raise ValueError('No trainable parameters for AdamW')
    return torch.optim.AdamW(groups, lr=s['lr'], betas=s['betas'], eps=s['eps'], weight_decay=s['weight_decay'])


def check_resume_optimizer(old, new):
    a, b = settings(old), settings(new)
    if a['name'] != b['name']:
        raise ValueError(f'Resume optimizer type mismatch: checkpoint={a["name"]}, YAML={b["name"]}. Start a new run instead.')
    if a != b:
        raise ValueError(f'Resume optimizer hyperparameter mismatch: checkpoint={a}, YAML={b}')
    for key in ('batch', 'accumulate', 'epochs', 'lrf'):
        if old[key] != new[key]:
            raise ValueError(f'Resume training configuration mismatch: {key}')


def describe_optimizer(opt):
    return (f'[OPTIMIZER] {type(opt).__name__} '+ ' '.join(
        f'group{i}: lr={g["lr"]:.8g}, weight_decay={g["weight_decay"]:.8g}, params={sum(p.numel() for p in g["params"])}'
        for i, g in enumerate(opt.param_groups)))
