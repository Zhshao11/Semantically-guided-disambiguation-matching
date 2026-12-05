"""Explicit all-component B0--B3 scratch assembly; no teacher/weight loader.

Reuses the registered ScratchK4H1 structural/router/locator objectives and
input/candidate rules. The only new connection is the approved trainable
locator + detached current-weight B3 review. Old frozen entry stays intact.
"""
import copy
import torch
from torch import nn

from .k4h1_scratch import ScratchK4H1
from .coarse import StructuralRetriever, supervision_geometry, neighborhood_mass_loss, sample_support
from .structure_region_routing import StructuralRegionRouter, retrieval_mass_loss
from .local_refinement import LocalEvidenceRefiner, shared_refinement_loss
from .cardinality_ablation import CardinalityAffine
from .candidate_mechanisms import MechanismAffine, mechanism_forward, mechanism_loss, B3_LABEL_POLICY
from .module_method_adapter import METHODS
from .four_branch_geometry import project
from .four_branch_smoke_audit import has_supervision


class NoTeacherMechanismScratch(ScratchK4H1):
    """Own independent trainable components; inherit only pure scratch helpers."""
    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = copy.deepcopy(config)
        if config['generator']['semantics']['enabled'] or config['teacher_enabled']:
            raise ValueError('This entry forbids teacher/semantics/distillation')
        self.tag = config['method_id']
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config['seed'])
            self.structure = StructuralRetriever(.1, image_hw=(256, 256))
            self.router = StructuralRegionRouter(**config['router'])
            self.locator = LocalEvidenceRefiner(config['foundation']['refiner'])
            common = CardinalityAffine(config['generator'])
            self.generator = MechanismAffine(config['generator'], config['mechanism'])
            self.generator.load_endpoint(common.state_dict())  # NEW random in-memory state, not old weights.
        if config['mechanism']['method'] != METHODS[self.tag]:
            raise ValueError('Method registration mismatch')
        self.train()

    def train(self, mode=True):
        return nn.Module.train(self, mode)

    def groups(self):
        return dict(structure=self.structure, router=self.router, locator=self.locator, generator=self.generator)

    def common_state(self):
        return {n: v for n, v in self.state_dict().items() if not n.startswith('generator.correction.')}

    def assemble(self, batch):
        p = self.pyramid(batch['image0'], batch['image1'])
        detached = {k: v.detach() for k, v in p.items()}
        ss, ts = batch['valid0'][:, None], batch['valid1'][:, None]
        a, r, region = self.banks(detached, ss, ts)
        raw, choice = self.inputs(detached, a, r, ss, batch['pair_names'])
        maps = self.locator.project(detached)
        return dict(pyramid=p, detached=detached, source_support=ss, target_support=ts,
                    a=a, r=r, region=region, raw=raw, choice=choice, maps=maps)

    def method(self, item):
        out, active, local = mechanism_forward(self.generator, item['raw'], refiner=self.locator,
            maps=item['maps'], pyramid=item['detached'], source_support=item['source_support'],
            target_support=item['target_support'], chunk=self.config['foundation']['refiner']['chunk_queries'],
            review_mode='scratch_current_locator')
        return dict(item, output=out, active=active, local=local)

    def direct_locator_loss(self, item, geometry, step):
        """Identical pre-review A/R candidates,24-source rule and old loss math."""
        matrix = geometry['gt_pixel_xy']
        centers = torch.cat([item['a']['pixel_xy'], item['r']['pixel_xy']], 2).detach()
        valid = torch.cat([item['a']['valid'], item['r']['valid']], 2)
        ids = (torch.arange(24, device=matrix.device)*5+step) % 144
        source = self.structure.source_pixel_xy[None].expand(len(matrix), -1, -1)
        loc = self.locator(item['maps'], source[:, ids], centers[:, ids], valid[:, ids],
                           item['source_support'], item['target_support'])
        losses, logs = [], []
        for j in [0, 1]:
            sl = slice(j*4, (j+1)*4)
            piece = {k: ({z: v[:, :, sl] for z, v in value.items()} if isinstance(value, dict)
                         else value[:, :, sl]) for k, value in loc.items()}
            loss, log = shared_refinement_loss(piece, geometry['gt_pixel_xy'][:, ids], geometry['supervised'][:, ids],
                centers[:, ids, sl], valid[:, ids, sl], self.config['locator_training'])
            losses.append(loss); logs.append(log)
        return sum(losses)/2, dict(A=logs[0], R=logs[1], query_source_ids=ids.detach().cpu().tolist(),
            query_budget_per_pair=24, candidate_slots_per_query=8,
            pre_review_candidate_valid=int(valid[:, ids].sum()),
            quality_supervised=sum(log['quality_positives']+log['quality_negatives'] for log in logs),
            reachable_capture=sum(log['capture'] for log in logs),
            policy='pre-review A4/R4; equal weighting; independent of method selection/review eligibility')

    def loss(self, batch, step):
        item = self.assemble(batch)
        p, ss, ts = item['pyramid'], item['source_support'], item['target_support']
        matrix = torch.eye(3, device=p['scores'].device)[None].repeat(len(ss), 1, 1)
        matrix[:, :2] = batch['A']
        geo = supervision_geometry(matrix, self.structure.source_pixel_xy, self.structure.target_pixel_xy,
                                   8., (256, 256), ss, ts)
        structural = neighborhood_mass_loss(p['scores'], geo)
        regional, region_log = retrieval_mass_loss(item['region'], geo['positive'], geo['supervised'])
        localization, local_log = self.direct_locator_loss(item, geo, step)
        # Only B3's review is no-grad; this method/scoring call retains autograd.
        item = self.method(item)
        axis = torch.arange(16, device=matrix.device, dtype=torch.float32)*16+7.5
        yy, xx = torch.meshgrid(axis, axis, indexing='ij')
        controls = torch.stack([xx, yy], -1).reshape(1, -1, 2).expand(len(ss), -1, -1)
        truth = project(matrix[:, :2][:, None], controls)[:, 0]
        keep = sample_support(ss, controls, (256, 256)) & sample_support(ts, truth, (256, 256))
        generated, detail = mechanism_loss(item['output'], item['active'], matrix, geo['supervised'], controls, keep,
            self.config['generator']['loss'], method=METHODS[self.tag],
            label_policy=B3_LABEL_POLICY if self.tag == 'B3' else None)
        terms = dict(structure=structural, router=regional, locator=localization, method=generated)
        total = sum(terms.values())  # Previously registered scratch four-objective equal sum.
        if not torch.isfinite(total):
            raise FloatingPointError('Nonfinite no-teacher scratch loss')
        eligible = bool(geo['supervised'].any()) or local_log['quality_supervised'] > 0 or has_supervision(detail, self.config['generator']['loss'])
        log = dict(terms={k: float(v.detach()) for k, v in terms.items()},
            method_components={k: float(detail[k].detach()) for k in ['auxiliary', 'initial_selection', 'final_selection', 'geometry', 'distillation']},
            supervised_queries=int(geo['supervised'].sum()), region_supervised=region_log['valid_queries'],
            localization=local_log, has_supervision=eligible, teacher=False,
            method_supervised_queries=detail['supervised_queries'],
            hard_valid=int(item['output']['hard_valid'].sum()), soft_valid=int(item['output']['soft_valid'].sum()))
        return total, log, item

    @torch.inference_mode()
    def predict_item(self, batch):
        return self.method(self.assemble(batch))
