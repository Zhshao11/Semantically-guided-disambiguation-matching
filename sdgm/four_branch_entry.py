"""Optional external hypothesis-stage wrapper; old algorithm files unchanged."""
import torch
from torch import nn

from .deferred_contracts import FeatureGeometry
from .four_branch_affine import FourBranchAffine
from .four_branch_semantics import SemanticProvider
from .local_refinement import frozen_pyramid
from .matching_foundation import run_matching
from .relation_foundation import frozen_relation_inputs


class FrozenFourBranchMatching(nn.Module):
    """Own the original modules frozen/eval, even after wrapper.train().

    The enabled result ends at four hypotheses; no locator/backend is called.
    The disabled result calls authentic run_matching, including its backend.
    Instantiate with enabled=False to bypass semantic weight loading entirely.
    """
    def __init__(self, model, context, refiner, projection, foundation_config, config,
                 *, region_router=None, enabled=True, semantic_provider=None):
        super().__init__()
        self.model, self.context, self.refiner, self.region_router = model, context, refiner, region_router
        self.projection = projection.detach() if isinstance(projection, torch.Tensor) else projection
        self.foundation_config, self.config, self.enabled = foundation_config, config, enabled
        self._freeze_originals()
        if enabled:
            if config['semantics']['enabled'] and config['semantics']['optical_input_range'] != 'minus_one_to_one':
                raise ValueError('Repository wrapper optical inputs use uint8/127.5-1; configure minus_one_to_one')
            self.generator = FourBranchAffine(config)
            self.semantics = semantic_provider if semantic_provider is not None else SemanticProvider(config['semantics'])
            if self.semantics.enabled != config['semantics']['enabled']:
                raise ValueError('Generator/provider semantic enabled flags differ')

    def _freeze_originals(self):
        for module in [self.model, self.context, self.refiner, self.region_router, self.projection]:
            if isinstance(module, nn.Module):
                module.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self._freeze_originals()
        return self

    def forward(self, optical, sar, source_support, target_support, *, method='A', sample_ids=None):
        if not self.enabled:
            return run_matching(self.model, self.context, self.refiner, self.projection, optical, sar,
                                source_support, target_support, method, self.foundation_config, region_router=self.region_router)
        self._freeze_originals()
        if method not in ['A', 'R']:
            raise ValueError('Frozen four-branch entry supports unchanged A/R candidate interfaces')
        if sample_ids is None:
            sample_ids = tuple(str(i) for i in range(len(optical)))
        with torch.no_grad():
            pyramid = frozen_pyramid(self.model, optical, sar)
            inputs, candidates = frozen_relation_inputs(self.model, self.context, pyramid, self.projection,
                source_support, target_support, method, sample_ids, dict(stage='four_branch_no_sampling'), self.region_router)
        geometry = FeatureGeometry(tuple(self.model.image_hw), tuple(pyramid['sar8'].shape[-2:]), (8., 8.), (3.5, 3.5))
        fields = self.semantics(optical, pyramid['sar8'], source_support, target_support, geometry)
        generator_inputs = {key: value for key, value in inputs.items() if key not in ['sample_ids', 'sampling_context']}
        output = self.generator(**generator_inputs, semantic_fields=fields)
        return dict(**output, inputs=generator_inputs, candidate_bank=candidates, semantic_fields=fields,
                    stage='hypothesis_output_before_any_refinement', refinement_calls=0, backend_calls=0)
