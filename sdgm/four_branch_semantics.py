"""Independent optical teacher / SAR adapter, with no GT in prediction."""
from pathlib import Path
import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from .coarse import sample_support
from .deferred_contracts import FeatureGeometry
from .deferred_refinement import native_feature_mask, sample_feature


def optical_teacher_input(optical, input_range):
    """Explicitly undo repository uint8/127.5-1 before audited preprocessing."""
    value = optical.detach()
    if not torch.isfinite(value).all():
        raise ValueError('Nonfinite optical image')
    if input_range == 'minus_one_to_one':
        if (value < -1-1e-6).any() or (value > 1+1e-6).any():
            raise ValueError('Configured optical input range is [-1,1]')
        return (value+1)*127.5
    if input_range == 'zero_to_255':
        if (value < 0).any() or (value > 255).any():
            raise ValueError('Configured optical input range is [0,255]')
        return value
    raise ValueError('Explicit optical_input_range required; no guessed image normalization')


def sample_context(field, xy, radii_px):
    """Keep center AND four axial samples per scale, in original pixels.

    Each sample independently requires full bilinear feature/native support.
    Outside samples are zeros with false availability, never border semantics.
    """
    offsets = [(0., 0.)]
    for radius in radii_px:
        if radius <= 0:
            raise ValueError('Context radii must be positive (center is implicit)')
        offsets.extend([(radius, 0.), (-radius, 0.), (0., radius), (0., -radius)])
    positions = xy[..., None, :] + xy.new_tensor(offsets)
    values, valid = sample_feature(field['feature'], positions, field['geometry'], field['valid'])
    shape = positions.shape[:-1]
    native = sample_support(field['native_support'], positions.reshape(len(xy), -1, 2), field['geometry'].image_hw).reshape(shape)
    valid = valid & native
    return torch.where(valid[..., None], values, 0.), valid


class FrozenDinoTeacher(nn.Module):
    """Reuse audited repository DINO loader/preprocessing; no network download."""
    def __init__(self, teacher_config, device='cpu'):
        super().__init__()
        for name in ['source_directory', 'weights_path']:
            if not Path(teacher_config[name]).exists():
                raise FileNotFoundError('Four-branch semantics requires local DINO '+name+': '+
                                        teacher_config[name]+'; explicitly disable semantics for ablation/tests')
        expected = teacher_config.get('weights_sha256', '')
        if len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
            raise ValueError('Pinned official teacher weights_sha256 is required before loading')
        digest = hashlib.sha256()
        with Path(teacher_config['weights_path']).open('rb') as file:
            for chunk in iter(lambda: file.read(1024*1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError('Teacher weights SHA256 does not match the pinned official artifact')
        from .semantic_teacher import load_teacher
        # The unchanged legacy loader creates weights_sha256 itself. Pass the
        # expected pin separately to avoid a duplicate keyword in its identity.
        loader_config = {key:value for key,value in teacher_config.items() if key != 'weights_sha256'}
        self.backbone, self.identity = load_teacher({'teacher': loader_config}, device)
        self.identity['expected_weights_sha256'] = expected
        self.identity['matches_pinned_weights_sha256'] = True
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, optical):
        from .semantic_teacher import teacher_preprocess
        tokens = self.backbone.forward_features(teacher_preprocess(optical))['x_norm_patchtokens']
        if tokens.shape[1:] != (324, 384):
            raise ValueError('Expected audited DINOv2-S/14 patch tokens')
        return F.normalize(tokens.transpose(1, 2).reshape(-1, 384, 18, 18), dim=1)


class SemanticProvider(nn.Module):
    """Adapter owns all trainable SAR semantic parameters; backbone is detached.

    Optional injected teacher is ONLY allowed with an explicit synthetic-test
    flag. It is never advertised as DINO or a real trained semantic model.
    """
    def __init__(self, config, teacher=None, *, synthetic_teacher_for_tests=False):
        super().__init__()
        self.config = dict(config)
        self.enabled = config['enabled']
        if not self.enabled:
            if teacher is not None:
                raise ValueError('Disabled semantics cannot take a teacher')
            self.teacher = None
            return
        if teacher is not None and not synthetic_teacher_for_tests:
            raise ValueError('Teacher injection requires explicit synthetic test mode')
        self.synthetic = synthetic_teacher_for_tests
        self.teacher = teacher if teacher is not None else FrozenDinoTeacher(config['teacher'])
        self.teacher.requires_grad_(False).eval()
        self.sar_adapter = nn.Sequential(nn.Conv2d(config['sar_structure_dim'], config['adapter_hidden'], 1),
                                         nn.GELU(), nn.Conv2d(config['adapter_hidden'], config['dimension'], 1))

    def train(self, mode=True):
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()
        return self

    def forward(self, optical, sar_structure, source_support, target_support, structure_geometry):
        if not self.enabled:
            return None
        if not self.synthetic and (tuple(optical.shape[1:]) != (1, 256, 256) or tuple(structure_geometry.image_hw) != (256, 256)):
            raise ValueError('Audited teacher preprocessing requires native256 optical raw [0,255]')
        if tuple(sar_structure.shape[-2:]) != structure_geometry.feature_hw:
            raise ValueError('SAR structure geometry mismatch')
        self.teacher.eval()
        with torch.no_grad():
            teacher_input = optical_teacher_input(optical, self.config['optical_input_range'])
            optical_feature = self.teacher(teacher_input).detach()
        if optical_feature.shape[1] != self.config['dimension']:
            raise ValueError('Teacher/adapter semantic dimensions mismatch')
        sar_feature = F.normalize(self.sar_adapter(sar_structure.detach()), dim=1)
        ih, iw = structure_geometry.image_hw
        fh, fw = optical_feature.shape[-2:]
        teacher_geometry = FeatureGeometry((ih, iw), (fh, fw), (iw/fw, ih/fh), ((iw/fw-1)/2, (ih/fh-1)/2))
        def field(feature, geometry, support):
            return dict(feature=feature, geometry=geometry, valid=native_feature_mask(support, geometry), native_support=support.detach())
        return dict(optical=field(optical_feature, teacher_geometry, source_support),
                    sar=field(sar_feature, structure_geometry, target_support),
                    metadata=dict(synthetic_teacher=self.synthetic, semantic_enabled=True,
                                  teacher_always_eval=True, sar_input='detached_SAR_structure',
                                  context_radii_px=self.config['context_radii_px'],
                                  optical_input_range=self.config['optical_input_range'], teacher_input_range='zero_to_255',
                                  teacher_geometry=teacher_geometry.manifest(), sar_geometry=structure_geometry.manifest(),
                                  visibility='native support is not cross-modal visibility; trusted masks belong in loss'))
