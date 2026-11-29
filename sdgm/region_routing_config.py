"""Review-config validation and paired learned/fixed spatial initialization."""

import hashlib
import json
from pathlib import Path

from .structure_region_routing import routing_variants


def load_region_config(path='configs/structure_region_routing.json'):
    cfg=json.loads(Path(path).read_text());reference=cfg['score_scale_reference']
    source=Path(reference['path'])
    if hashlib.sha256(source.read_bytes()).hexdigest()!=reference['sha256']:
        raise ValueError('Structural scale reference changed')
    receipt=json.loads(source.read_text())
    if receipt['validation_used'] or receipt['split']!='fixed_training_monitor_only':
        raise ValueError('Routing scale must come from training-only reference')
    if receipt[reference['field']]!=reference['value'] or cfg['module']['reference_structural_std']!=reference['value']:
        raise ValueError('Mismatch between structural logit scale and routing bound')
    return cfg


def build_region_variants(config):
    """No optimizer, data access, training loop or checkpoint loading."""
    return routing_variants(**config['module'])
