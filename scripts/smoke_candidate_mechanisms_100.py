"""Explicitly authorized fixed-train8 smoke, never a formal-training entry.

Each invocation is one independent main or recovery process. The immutable
review proposal is overlaid ONLY by its separate human authorization record.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from scripts.check_four_branch_zero_update import TrainSubset, state_sha
from scripts.train_cardinality_4x1 import Runtime as CandidateRuntime
from scripts.smoke_four_branch_100 import model_state, load_model, rng_state, restore_rng, save_pack
from scripts.evaluate_four_branch_localization import evaluation_domain
from sdgm.cardinality_ablation import CardinalityAffine
from sdgm.cardinality_control import sha256
from sdgm.cardinality_zero_update import TrainOnlyAccess, strict_state_load, verify_sources, single_projection_diagnostics
from sdgm.candidate_mechanisms import MechanismAffine, mechanism_forward, mechanism_loss, terminal_once, B3_LABEL_POLICY
from sdgm.candidate_mechanism_diagnostics import pair_diagnostics, export_pair
from sdgm.coarse import StructuralRetriever, supervision_geometry, sample_support
from sdgm.context_descriptors import ContextDescriptorHead, orthogonal_projection
from sdgm.deferred_contracts import FeatureGeometry
from sdgm.deferred_locator_adaptation import AdaptableSharedLocator
from sdgm.four_branch_entry import FrozenFourBranchMatching
from sdgm.four_branch_geometry import control_grid, project
from sdgm.four_branch_smoke_audit import SmokeProgress, has_supervision, compare_states, object_digest
from sdgm.local_refinement import LocalEvidenceRefiner, frozen_pyramid
from sdgm.structure_region_routing import StructuralRegionRouter


AUTH = 'configs/candidate_mechanisms_smoke100_authorization_20261204.json'
COMPONENTS = ['distillation', 'auxiliary', 'initial_selection', 'final_selection', 'geometry']


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def append(path, value):
    with Path(path).open('a') as file:
        file.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n')


def cpu_model(wrapper):
    return {part: {k: v.detach().cpu().clone() for k, v in state.items()}
            for part, state in model_state(wrapper).items()}


def modes(wrapper):
    return {k: m.training for k, m in wrapper.named_modules()}


def set_modes(wrapper, saved):
    assert set(saved) == set(dict(wrapper.named_modules()))
    for k, m in wrapper.named_modules():
        m.training = saved[k]


def admission(args):
    auth = read(AUTH)
    assert auth['configuration_locked'] is True and auth['smoke_execution_authorized'] is True
    assert auth['formal_training_authorized'] is False
    assert sha256(auth['configuration_path']) == auth['configuration_sha256']
    assert sha256(auth['parameter_inventory_path']) == auth['parameter_inventory_sha256']
    cfg = read(auth['configuration_path'])
    manifest = read(args.source_manifest)
    assert manifest['configuration_base_commit'] == auth['configuration_base_commit']
    assert manifest['execution_commit'] == args.execution_commit
    assert manifest['authorization_sha256'] == sha256(AUTH)
    verify_sources(manifest['files'])
    verify_sources(cfg['reviewed_source_hashes'])
    assert cfg['update_budget']['per_method_target_actual_updates'] == 100
    assert cfg['update_budget']['per_method_max_main_loops'] == 150
    assert cfg['restore_check_proposal']['extra_actual_updates_target'] == 2
    assert cfg['restore_check_proposal']['max_extra_loops'] == 8
    assert cfg['execution']['method_order'] == auth['method_order']
    return auth, cfg, manifest


class Runtime:
    def __init__(self, args, output, auth, cfg, manifest, access):
        self.args, self.output, self.auth, self.cfg = args, output, auth, cfg
        self.manifest, self.access = manifest, access
        self.optimizer = None
        self.entry = next(m for m in cfg['methods'] if m['id'] == args.method)
        self.method = self.entry['method']
        self.method_cfg = read(self.entry['reviewed_config'])
        reference = self.reference = read(self.method_cfg['reference_config'])
        zero = read(self.method_cfg['zero_check'])
        gcfg = self.gcfg = read(reference['generator_config'])
        cp = reference['checkpoints']
        teacher = gcfg['semantics']['teacher']
        self.sources = {v['path']: v['sha256'] for v in cp.values()}
        self.sources.update({teacher['weights_path']: teacher['weights_sha256'],
                             cfg['initialization']['endpoint']['path']: cfg['initialization']['endpoint']['sha256'],
                             zero['reference_eight']: zero['reference_eight_sha256']})
        verify_sources(self.sources)
        ex = cfg['execution']
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ex['CUBLAS_WORKSPACE_CONFIG']
        torch.set_num_threads(ex['CPU_threads'])
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = ex['cudnn_benchmark']
        torch.backends.cudnn.deterministic = ex['cudnn_deterministic']
        torch.use_deterministic_algorithms(ex['deterministic_algorithms'])
        self.device = torch.device(ex['device'])
        torch.cuda.set_device(self.device)
        prop = torch.cuda.get_device_properties(self.device)
        assert str(prop.uuid).removeprefix('GPU-') == ex['physical_GPU_uuid'].removeprefix('GPU-')
        assert platform.python_version() == '3.10.20'
        assert torch.__version__ == '2.11.0+cu128'
        self.environment = dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(), device=str(self.device), gpu_uuid=str(prop.uuid), gpu_name=prop.name,
            execution=ex, bitwise_CUDA_claim=False, executable=sys.executable)
        parent = self.parent = read(reference['parent_data_config'])
        foundation = self.foundation = read(reference['foundation_config'])
        pipeline = read(reference['pipeline_config'])
        context_cfg = read(foundation['context_config'])
        region_cfg = read(reference['region_config'])
        structure = StructuralRetriever(parent['temperature'], image_hw=(256, 256))
        context = ContextDescriptorHead()
        legacy = self.legacy = LocalEvidenceRefiner(foundation['refiner'])
        locator = AdaptableSharedLocator(legacy, pipeline, reference['locator_mode'])
        router = StructuralRegionRouter(**region_cfg['module'])
        self.frozen = dict(structure=structure, context=context, mature_legacy_eval=legacy,
                           locator128_256=locator, region_generator=router)
        refs = dict(structure=torch.load(cp['structure']['path'], map_location='cpu', weights_only=False)['model'],
            context=torch.load(cp['context']['path'], map_location='cpu', weights_only=False)['head'],
            mature_legacy_eval=torch.load(cp['legacy_refiner']['path'], map_location='cpu', weights_only=False)['head'],
            locator128_256=torch.load(cp['locator128_256']['path'], map_location='cpu', weights_only=False)['locators'][reference['locator_mode']],
            region_generator=torch.load(cp['region']['path'], map_location='cpu', weights_only=False)['router'])
        for name in ['structure', 'context', 'locator128_256', 'region_generator', 'mature_legacy_eval']:
            strict_state_load(self.frozen[name], refs[name])
        wrapper = FrozenFourBranchMatching(structure, context, locator, orthogonal_projection(context_cfg['projection_seed']),
            foundation, read('configs/four_branch_affine.json'), region_router=router)
        endpoint = self.endpoint = torch.load(cfg['initialization']['endpoint']['path'], map_location='cpu', weights_only=False)
        assert endpoint['progress'] == dict(loops=5000, actual_updates=5000, natural_skips=0)
        assert endpoint['generator_config'] == gcfg
        public_rng = torch.get_rng_state().clone()
        wrapper.generator = MechanismAffine(gcfg, self.entry['mechanism'])
        wrapper.generator.load_endpoint(endpoint['model']['generator'])
        assert torch.equal(public_rng, torch.get_rng_state())
        strict_state_load(wrapper.semantics.sar_adapter, endpoint['model']['sar_adapter'])
        refs['teacher'] = {'backbone.'+k: v for k, v in torch.load(teacher['weights_path'], map_location='cpu', weights_only=True).items()}
        strict_state_load(wrapper.semantics.teacher, refs['teacher'])
        self.frozen['teacher'] = wrapper.semantics.teacher
        self.wrapper = wrapper.to(self.device)
        legacy.to(self.device).requires_grad_(False).eval()
        wrapper.train()
        self.frozen_hashes = {k: state_sha(m) for k, m in self.frozen.items()}
        assert self.frozen_hashes == endpoint['frozen_state_hashes']
        self.frozen_values = {name: {k: v.detach().clone() for k, v in m.state_dict().items()} for name, m in self.frozen.items()}
        tensor_rows = []
        for name, module in self.frozen.items():
            for k, v in module.state_dict().items():
                target = refs[name][k]
                assert v.dtype == target.dtype and torch.equal(v.cpu(), target.cpu()), name+'.'+k
                tensor_rows.append(dict(module=name, name=k, shape=list(v.shape), dtype=str(v.dtype),
                                        reference_sha256=object_digest(target), actual_sha256=object_digest(v), exact=True))
        assert len(tensor_rows) == cfg['frozen']['expected_tensor_audit_entries']
        write(output/'frozen_initial.json', dict(state_sha256=self.frozen_hashes, tensors=tensor_rows))
        del refs
        self.projection_hash = object_digest(wrapper.projection)
        self.named = [('generator.'+k, p) for k, p in wrapper.generator.named_parameters()]
        self.named += [('sar_adapter.'+k, p) for k, p in wrapper.semantics.sar_adapter.named_parameters()]
        self.params = [p for _, p in self.named]
        inventory = read(auth['parameter_inventory_path'])[args.method]
        actual = [dict(name=n, shape=list(p.shape), dtype=str(p.dtype), numel=p.numel(),
            group='new_correction' if n.startswith('generator.correction.') else 'common_generator' if n.startswith('generator.') else 'common_sar_adapter',
            requires_grad=p.requires_grad, weight_decay=cfg['shared_optimizer_proposal']['weight_decay'],
            learning_rate=cfg['shared_optimizer_proposal']['learning_rate']) for n, p in self.named]
        assert actual == inventory['parameters']
        assert object_digest(model_state(wrapper)) == inventory['initial_trainable_state_digest']
        assert {id(p) for p in wrapper.parameters() if p.requires_grad} == {id(p) for p in self.params}
        self.initial = cpu_model(wrapper)
        write(output/'parameter_inventory_admission.json', dict(all_names_shapes_dtypes_order_values_exact=True,
            actual_parameters=actual, initial_state_digest=object_digest(model_state(wrapper)),
            expected_state_digest=inventory['initial_trainable_state_digest']))
        self.baseline = CardinalityAffine(gcfg).to(self.device).requires_grad_(False).eval()
        strict_state_load(self.baseline, endpoint['model']['generator'])
        def no256(*a, **kw):
            raise RuntimeError('256 locator is forbidden in bounded smoke')
        for name in ['project', 'refine_stage', 'finish', 'forward']:
            setattr(locator, name, no256)
        self.calls = dict(optimizer_steps=0, terminal_backend=0, mature_locator=0, teacher=0)
        self.process_optimizer_steps = 0
        legacy.register_forward_hook(lambda *a: self.calls.__setitem__('mature_locator', self.calls['mature_locator']+1))
        wrapper.semantics.teacher.register_forward_hook(lambda *a: self.calls.__setitem__('teacher', self.calls['teacher']+1))
        import sdgm.four_branch_localization as terminal_module
        backend = terminal_module.robust_affine
        def counted(*a, **kw):
            self.calls['terminal_backend'] += 1
            return backend(*a, **kw)
        terminal_module.robust_affine = counted
        self.assert_frozen()
        self.samples = read(zero['reference_eight'])
        access.allowed_images = {str(Path(r[side+'_path']).resolve()) for r in self.samples['records'] for side in ['optical', 'sar']}
        data = TrainSubset(Path(reference['family_root']), parent, zero['sample_policy'])
        assert dict(original_indices=data.original_indices, records=data.records,
                    plans=[data.transform_record(i) for i in range(len(data))]) == self.samples
        self.batches = []
        for begin in range(0, 8, 2):
            cpu = default_collate([data[j] for j in [begin, begin+1]])
            self.batches.append({k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in cpu.items()})
        self.input_runtime = object.__new__(CandidateRuntime)
        self.input_runtime.wrapper, self.input_runtime.device, self.input_runtime.cfg = wrapper, self.device, reference
        self.candidate_hashes = {}
        self.coverage = {str(s): 0 for b in self.batches for s in b['id']}
        self.upstream_gradient_seen = False
        self.upstream_update_seen = False
        restore_rng(endpoint['rng'], self.device)
        write(output/'admission.json', dict(configuration_locked=True, smoke_execution_authorized=True,
            formal_training_authorized=False, configuration_base_commit=auth['configuration_base_commit'],
            execution_commit=args.execution_commit, configuration_sha256=auth['configuration_sha256'],
            inventory_sha256=auth['parameter_inventory_sha256'], environment=self.environment,
            source_manifest_sha256=sha256(args.source_manifest), initial_state_digest=object_digest(model_state(wrapper)),
            common_generator_digest=object_digest(endpoint['model']['generator']),
            common_sar_adapter_digest=object_digest(endpoint['model']['sar_adapter']), method=args.method))

    def assert_frozen(self):
        checked = 0
        for name, module in self.frozen.items():
            assert all(not child.training for child in module.modules()), name
            assert all(not p.requires_grad and p.grad is None for p in module.parameters()), name
            for k, v in module.state_dict().items():
                assert torch.equal(v, self.frozen_values[name][k]), name+'.'+k
                checked += 1
        assert object_digest(self.wrapper.projection) == self.projection_hash
        if self.optimizer is not None:
            ids = {id(p) for g in self.optimizer.param_groups for p in g['params']}
            assert not any(id(p) in ids for m in self.frozen.values() for p in m.parameters())
        return dict(all_exact=True, checked_state_tensors=checked, all_eval=True,
                    requires_grad_false=True, gradients_none=True, excluded_from_optimizer=True)

    def construct_optimizer(self):
        c = self.cfg['shared_optimizer_proposal']
        self.optimizer = torch.optim.AdamW(self.params, lr=c['learning_rate'], weight_decay=c['weight_decay'],
            betas=tuple(c['betas']), eps=c['eps'], foreach=c['foreach'], fused=c['fused'],
            amsgrad=c['amsgrad'], maximize=c['maximize'])
        assert not self.optimizer.state
        def stepped(*a):
            self.calls['optimizer_steps'] += 1
            self.process_optimizer_steps += 1
        self.optimizer.register_step_post_hook(stepped)
        self.scheduler = torch.optim.lr_scheduler.ConstantLR(self.optimizer, factor=1., total_iters=1)
        write(self.output/'optimizer.json', dict(state_initially_empty=True,
            parameter_names=[n for n, _ in self.named], groups=[{k: v for k, v in g.items() if k != 'params'} for g in self.optimizer.param_groups],
            scheduler=self.scheduler.state_dict()))
        self.assert_frozen()

    def forward(self, index):
        b = self.batches[index]
        with torch.no_grad():
            pyramid = frozen_pyramid(self.wrapper.model, b['optical'], b['sar'])
            x, meta = self.input_runtime.inputs(b, pyramid)
            maps = self.legacy.project(pyramid)
            controls = control_grid((256, 256), x['source_xy'], self.gcfg['module']['control_grid'])
            truth = project(b['matrix'][:, :2][:, None], controls)[:, 0]
            valid = sample_support(b['source_support'], controls, (256, 256)) & sample_support(b['target_support'], truth, (256, 256))
            supervised = supervision_geometry(b['matrix'], self.wrapper.model.source_pixel_xy, self.wrapper.model.target_pixel_xy,
                self.parent['positive_radius_px'], image_hw=(256, 256), source_support=b['source_support'], target_support=b['target_support'])['supervised']
        assert meta['candidate_fingerprint'] == meta['full_candidate_fingerprint']
        self.candidate_hashes.setdefault(str(index), meta['candidate_fingerprint'])
        assert self.candidate_hashes[str(index)] == meta['candidate_fingerprint']
        if self.args.method != 'B0':
            b0 = read(Path(self.args.root)/'B0/main/monitor_000/receipt.json')
            assert b0['candidate_hashes'][str(index)] == meta['candidate_fingerprint']
        fields = self.wrapper.semantics(b['optical'], pyramid['sar8'], b['source_support'], b['target_support'],
                                      FeatureGeometry((256, 256), (32, 32), (8., 8.), (3.5, 3.5)))
        out, active, local = mechanism_forward(self.wrapper.generator, x, semantic_fields=fields, refiner=self.legacy,
            maps=maps, pyramid=pyramid, source_support=b['source_support'], target_support=b['target_support'],
            chunk=self.foundation['refiner']['chunk_queries'])
        loss, detail = mechanism_loss(out, active, b['matrix'], supervised, controls, valid, self.gcfg['loss'],
            method=self.method, label_policy=self.entry['label_policy'].get('b3_loss'), semantic_fields=fields)
        if self.method == 'refine_before_select':
            assert detail['label_protocol'] == B3_LABEL_POLICY
            assert torch.equal(out['diagnostics']['candidate_valid'], active['candidate_valid'] & active['source_valid'][..., None])
            assert not (detail['labels']['positive'] & ~active['candidate_valid']).any()
            assert not (out['final_prob'][..., :4] * ~active['candidate_valid'][:, None]).any()
        return dict(out=out, active=active, local=local, raw=x, meta=meta, maps=maps, batch=b, fields=fields,
                    loss=loss, detail=detail)

    def pack(self, progress):
        return copy.deepcopy(dict(model=model_state(self.wrapper), optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(), rng=rng_state(self.device), progress=progress.state_dict(),
            coverage=self.coverage, candidate_hashes=self.candidate_hashes, next_batch=progress.loops % 4,
            modes=modes(self.wrapper), frozen_state_hashes=self.frozen_hashes, sources=self.sources,
            config_sha256=self.auth['configuration_sha256'], inventory_sha256=self.auth['parameter_inventory_sha256'],
            authorization_sha256=sha256(AUTH), execution_commit=self.args.execution_commit, method=self.args.method,
            samples=self.samples, calls=self.calls, upstream_gradient_seen=self.upstream_gradient_seen,
            upstream_update_seen=self.upstream_update_seen, all_gradients_cleared=all(p.grad is None for p in self.params)))

    def save(self, name, progress):
        value = self.pack(progress)
        path = self.output/(name+'.pt')
        save_pack(path, value)
        loaded = torch.load(path, map_location='cpu', weights_only=False)
        assert object_digest(loaded) == object_digest(value)
        append(self.output/'checkpoint_roundtrips.jsonl', dict(path=path.name, sha256=sha256(path),
            update=progress.actual_updates, loops=progress.loops, roundtrip_exact=True))

    def restore(self, path):
        p = torch.load(path, map_location='cpu', weights_only=False)
        assert p['method'] == self.args.method and p['execution_commit'] == self.args.execution_commit
        assert p['config_sha256'] == self.auth['configuration_sha256'] and p['inventory_sha256'] == self.auth['parameter_inventory_sha256']
        assert p['authorization_sha256'] == sha256(AUTH)
        assert p['frozen_state_hashes'] == self.frozen_hashes and p['sources'] == self.sources and p['samples'] == self.samples
        assert p['all_gradients_cleared'] and p['next_batch'] == p['progress']['loops'] % 4
        load_model(self.wrapper, p['model'])
        self.optimizer.load_state_dict(p['optimizer'])
        self.scheduler.load_state_dict(p['scheduler'])
        set_modes(self.wrapper, p['modes'])
        self.coverage, self.candidate_hashes = p['coverage'], p['candidate_hashes']
        self.calls = p['calls']
        self.upstream_gradient_seen, self.upstream_update_seen = p['upstream_gradient_seen'], p['upstream_update_seen']
        restore_rng(p['rng'], self.device)
        self.wrapper.zero_grad(set_to_none=True)
        assert object_digest(model_state(self.wrapper)) == object_digest(p['model'])
        assert object_digest(self.optimizer.state_dict()) == object_digest(p['optimizer'])
        assert object_digest(self.scheduler.state_dict()) == object_digest(p['scheduler'])
        assert object_digest(rng_state(self.device)) == object_digest(p['rng'])
        self.assert_frozen()
        return SmokeProgress(**p['progress'])

    def step(self, progress, extra_index=None):
        before = progress.state_dict()
        index = progress.loops % 4
        self.wrapper.zero_grad(set_to_none=True)
        initial = {n: p.detach().clone() for n, p in self.named}
        rng_before = object_digest(rng_state(self.device))
        item = self.forward(index)
        loss, detail = item['loss'], item['detail']
        assert torch.isfinite(loss), 'nonfinite loss; stop, never count as skip'
        eligible = has_supervision(detail, self.gcfg['loss'])
        gradients, norm = {}, None
        steps_before = self.calls['optimizer_steps']
        if eligible:
            loss.backward()
            for n, p in self.named:
                assert p.grad is None or torch.isfinite(p.grad).all(), n
                gradients[n] = dict(present=p.grad is not None, norm=0. if p.grad is None else float(p.grad.norm()), finite=True)
            self.assert_frozen()
            norm = float(torch.nn.utils.clip_grad_norm_(self.params, self.cfg['shared_optimizer_proposal']['gradient_clip']['max_norm'], error_if_nonfinite=True))
            self.optimizer.step()
            self.scheduler.step()
        progress.advance(not eligible)
        assert self.calls['optimizer_steps']-steps_before == int(eligible)
        delta = {n: dict(l2=float((p.detach()-initial[n]).double().norm()), max_abs=float((p.detach()-initial[n]).abs().max())) for n, p in self.named}
        upgrad = any(v['norm'] > 0 for n, v in gradients.items() if n.startswith('generator.correction.network.0.'))
        upchange = any(v['max_abs'] > 0 for n, v in delta.items() if n.startswith('generator.correction.network.0.'))
        if before['actual_updates'] >= 1 and eligible:
            self.upstream_gradient_seen |= upgrad
            self.upstream_update_seen |= upchange
        if not eligible:
            assert not any(v['max_abs'] for v in delta.values())
        for sid in item['meta']['sample_ids']:
            self.coverage[str(sid)] += 1
        self.wrapper.zero_grad(set_to_none=True)
        frozen = self.assert_frozen()
        for group in self.optimizer.param_groups:
            assert group['lr'] == self.cfg['shared_optimizer_proposal']['learning_rate']
        row = dict(phase=self.args.phase, **progress.state_dict(), batch_index=index, sample_ids=item['meta']['sample_ids'],
            candidate_methods=item['meta']['candidate_methods'], candidate_fingerprint=item['meta']['candidate_fingerprint'],
            eligible=eligible, skipped=not eligible, natural_skip_reason=None if eligible else 'unchanged_has_supervision_false',
            actual_optimizer_step_delta=self.calls['optimizer_steps']-steps_before,
            loss=float(loss.detach()), loss_components={k: float(detail[k].detach()) for k in COMPONENTS},
            supervised_queries=int(detail['supervised_queries']), distillation_samples=int(detail['distillation_log']['samples']),
            gradient_norm_before_clip=norm, gradients=gradients, parameter_step_deltas=delta,
            optimizer_parameter_steps={n: int(self.optimizer.state[p]['step']) if p in self.optimizer.state and 'step' in self.optimizer.state[p] else 0 for n, p in self.named},
            upstream_data_gradient_this_step=upgrad, upstream_parameter_change_this_step=upchange,
            frozen=frozen, gradients_cleared=all(p.grad is None for p in self.params),
            rng_before=rng_before, rng_after=object_digest(rng_state(self.device)), artificial_probe_updates=0,
            recovery_extra_loop=extra_index)
        append(self.output/'update_ledger.jsonl', row)
        append(self.output/'frozen_updates.jsonl', dict(phase=self.args.phase, **progress.state_dict(), **frozen))
        print(json.dumps({k: row[k] for k in ['phase', 'loops', 'actual_updates', 'natural_skips', 'batch_index', 'loss', 'skipped']}), flush=True)
        return row

    @torch.no_grad()
    def monitor(self, update, full):
        saved_rng, saved_modes = rng_state(self.device), modes(self.wrapper)
        saved_state = object_digest(model_state(self.wrapper))
        self.wrapper.eval()
        directory = self.output/('monitor_%03d' % update)
        directory.mkdir()
        rows, compact = [], []
        for bi in range(4):
            item = self.forward(bi)
            b, raw, active, out, local, meta = [item[k] for k in ['batch', 'raw', 'active', 'out', 'local', 'meta']]
            baseline = self.baseline(**raw, semantic_fields=item['fields'])
            controls, valid = evaluation_domain(b, raw, dict(comparison=dict(control_grid=[17, 17])))
            mech = out['diagnostics']['mechanism']
            mechanism_stats = {}
            for k in ['support', 'neighbor_support', 'support_per_factor', 'delta', 'shared_anchor_conflict_count', 'shared_anchor_comparison_count']:
                if k in mech:
                    v = mech[k].detach().float()
                    mechanism_stats[k] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()), std=float(v.std(unbiased=False)), sum=float(v.sum()))
            compact.append(dict(batch=bi, loss=float(item['loss']), loss_components={k: float(item['detail'][k]) for k in COMPONENTS},
                                mechanism=mechanism_stats, candidate_fingerprint=meta['candidate_fingerprint']))
            for i in range(2):
                if full:
                    before_backend, before_locator = self.calls['terminal_backend'], self.calls['mature_locator']
                    terminal = terminal_once(self.method, out, active, raw, local, i, self.legacy, item['maps'], b['source_support'], b['target_support'], self.foundation)
                    assert self.calls['terminal_backend']-before_backend == terminal['backend_calls'] <= 1
                    if self.method == 'refine_before_select':
                        assert self.calls['mature_locator'] == before_locator
                else:
                    terminal = dict(selected=None, inliers=None, final=None, localized=None, backend_calls=0, failure_stage='not_evaluated_at_compact_monitor')
                row, arrays = pair_diagnostics(out, baseline, raw, active, local, terminal, meta, i, b['matrix'], controls, valid)
                row.update(update=update, method=self.method, source_group_id=b['family_id'][i],
                    hard_valid=bool(out['hard_valid'][i, 0]), soft_valid=bool(out['soft_valid'][i, 0]))
                good = {}
                for stage in ['before_support', 'after_correction', 'after_feedback']:
                    choice = arrays[stage+'_choice']
                    good[stage] = (choice < 4) & arrays['correct_active'].gather(-1, choice.clamp_max(3)[..., None]).squeeze(-1)
                recovered = ~good['before_support'] & good['after_correction']
                row['method_chain'] = dict(correction_recovers=int(recovered.sum()),
                    correction_loses=int((good['before_support'] & ~good['after_correction']).sum()),
                    feedback_cancels_recovery=int((recovered & ~good['after_feedback']).sum()),
                    feedback_keeps_recovery=int((recovered & good['after_feedback']).sum()),
                    feedback_correct_grid8_cells=int((arrays['after_feedback_correct_grid8'] > 0).sum()),
                    active_correct_grid8_cells=int((arrays['active_coverage_grid8'] > 0).sum()))
                if 'support' in mech:
                    support = mech['support'][i]
                    keep = active['candidate_valid'][i]
                    spread = support.masked_fill(~keep, -torch.inf).amax(-1)-support.masked_fill(~keep, torch.inf).amin(-1)
                    spread = spread[keep.sum(-1) >= 2]
                    row['method_chain']['candidate_support_spread_mean'] = float(spread.mean()) if spread.numel() else None
                    row['method_chain']['sources_with_different_candidate_support'] = int((spread > 0).sum())
                if full:
                    row = export_pair(directory/'arrays'/('%02d' % (bi*2+i)), row, arrays,
                        dict(config=self.method_cfg, configuration_sha256=self.auth['configuration_sha256'], execution_commit=self.args.execution_commit,
                             source_id=meta['source_ids'][i], candidate_id=meta['candidate_ids'][i], input_fingerprint=meta['candidate_fingerprint'],
                             source_manifest_sha256=sha256(self.args.source_manifest), baseline='fixed audited endpoint'))
                else:
                    row = {k: row[k] for k in ['pair_id', 'hard_valid', 'soft_valid', 'projection', 'raw_correct_unique_sources', 'active_correct_unique_sources', 'stages', 'method_chain']}
                    row['correct_coverage_grid8_cells'] = int((arrays['active_coverage_grid8'] > 0).sum())
                rows.append(row)
                append(directory/'pairs.jsonl', row)
        restore_rng(saved_rng, self.device)
        set_modes(self.wrapper, saved_modes)
        assert object_digest(model_state(self.wrapper)) == saved_state
        assert object_digest(rng_state(self.device)) == object_digest(saved_rng)
        self.assert_frozen()
        write(directory/'receipt.json', dict(update=update, full_nodes=full, pairs=8, candidate_hashes=self.candidate_hashes,
            compact_batches=compact, full_terminal=full, model_unchanged=True, RNG_restored_exact=True, modes_restored_exact=True,
            no_checkpoint_selection=True, scope='historical train8;17x17; candidate<=2px; final<=3px; not official SR'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True, choices=['B0', 'B1', 'B2', 'B3'])
    parser.add_argument('--phase', required=True, choices=['main', 'recovery'])
    parser.add_argument('--root', required=True)
    parser.add_argument('--source-manifest', required=True)
    parser.add_argument('--execution-commit', required=True)
    args = parser.parse_args()
    auth, cfg, manifest = admission(args)
    root = Path(args.root)
    output = root/args.method/args.phase
    output.mkdir(parents=True, exist_ok=False)
    access = TrainOnlyAccess(cfg['data']['family_root'])
    def guard(event, arguments):
        if event == 'open' and isinstance(arguments[0], (str, bytes, os.PathLike)):
            access.check(os.fsdecode(arguments[0]))
    sys.addaudithook(guard)
    state, progress, started = None, SmokeProgress(), time.perf_counter()
    try:
        write(output/'authorization.json', auth)
        write(output/'locked_configuration.json', cfg)
        write(output/'execution_source.json', manifest)
        state = Runtime(args, output, auth, cfg, manifest, access)
        state.construct_optimizer()
        if args.phase == 'main':
            state.monitor(0, True)
            state.save('update_000', progress)
            while progress.actual_updates < 100 and progress.loops < 150:
                row = state.step(progress)
                if not row['skipped']:
                    if progress.actual_updates in [25, 50, 75]:
                        state.monitor(progress.actual_updates, False)
                    if progress.actual_updates == 100:
                        state.monitor(100, True)
                    if progress.actual_updates in [25, 50, 52, 75, 100]:
                        state.save('update_%03d' % progress.actual_updates, progress)
                if progress.loops % 10 == 0:
                    state.save('last', progress)
            if progress.actual_updates < 100:
                state.save('incomplete', progress)
            counts = dict(main_loops=progress.loops, main_actual_updates=progress.actual_updates,
                main_natural_skips=progress.natural_skips, artificial_probe_actual_updates=0,
                recovery_extra_loops=0, recovery_extra_actual_updates=0, recovery_extra_natural_skips=0)
            assert state.calls['optimizer_steps'] == progress.actual_updates
        else:
            main_dir = root/args.method/'main'
            assert read(main_dir/'receipt.json')['counts']['main_actual_updates'] == 100
            progress = state.restore(main_dir/'update_050.pt')
            assert progress.actual_updates == 50
            initial_progress = progress.state_dict()
            start_calls = state.calls['optimizer_steps']
            while progress.actual_updates < 52 and progress.loops-initial_progress['loops'] < 8:
                state.step(progress, extra_index=progress.loops-initial_progress['loops']+1)
            counts = dict(main_loops=0, main_actual_updates=0, main_natural_skips=0, artificial_probe_actual_updates=0,
                recovery_extra_loops=progress.loops-initial_progress['loops'],
                recovery_extra_actual_updates=progress.actual_updates-initial_progress['actual_updates'],
                recovery_extra_natural_skips=progress.natural_skips-initial_progress['natural_skips'])
            assert state.calls['optimizer_steps']-start_calls == counts['recovery_extra_actual_updates']
            comparison = dict(passed=False, status='incomplete', counts=counts)
            if counts['recovery_extra_actual_updates'] == 2:
                expected = torch.load(main_dir/'update_052.pt', map_location='cpu', weights_only=False)
                actual = state.pack(progress)
                for key in ['progress', 'coverage', 'candidate_hashes', 'next_batch', 'modes', 'frozen_state_hashes', 'samples', 'rng', 'calls']:
                    assert object_digest(actual[key]) == object_digest(expected[key]), key
                tolerance = cfg['restore_check_proposal']['comparison']
                comparisons = {k: compare_states(actual[k], expected[k], tolerance['model_optimizer_scheduler_atol'], tolerance['model_optimizer_scheduler_rtol']) for k in ['model', 'optimizer', 'scheduler']}
                main_rows = [read_line for read_line in map(json.loads, (main_dir/'update_ledger.jsonl').read_text().splitlines())
                             if initial_progress['loops'] < read_line['loops'] <= expected['progress']['loops']]
                replay_rows = list(map(json.loads, (output/'update_ledger.jsonl').read_text().splitlines()))
                assert len(main_rows) == len(replay_rows)
                for a, b in zip(main_rows, replay_rows):
                    for k in ['loops', 'actual_updates', 'natural_skips', 'batch_index', 'sample_ids', 'candidate_methods', 'candidate_fingerprint', 'eligible', 'rng_before', 'rng_after']:
                        assert a[k] == b[k], k
                    np.testing.assert_allclose(a['loss'], b['loss'], atol=tolerance['loss_atol'], rtol=tolerance['loss_rtol'])
                    for k in COMPONENTS:
                        np.testing.assert_allclose(a['loss_components'][k], b['loss_components'][k], atol=tolerance['loss_atol'], rtol=tolerance['loss_rtol'])
                comparison = dict(passed=True, comparisons=comparisons, exact_identity_rng_schedule_counters=True,
                    loss_comparison=True, counts=counts, main_endpoint_not_overwritten=True, attempts=1)
            write(output/'recovery_comparison.json', comparison)
            state.save('replayed_052' if progress.actual_updates == 52 else 'incomplete', progress)
        frozen = state.assert_frozen()
        hashes = {k: state_sha(m) for k, m in state.frozen.items()}
        assert hashes == state.frozen_hashes
        verify_sources(manifest['files'])
        assert len(access.opened_images) == 16 and not access.denied
        final = cpu_model(state.wrapper)
        changes = {part+'.'+k: dict(l2=float((v.double()-state.initial[part][k].double()).norm()),
                    max_abs=float((v-state.initial[part][k]).abs().max())) for part, values in final.items() for k, v in values.items()}
        write(output/'parameter_endpoint_changes.json', changes)
        write(output/'frozen_final.json', dict(**frozen, initial_hashes=state.frozen_hashes, final_hashes=hashes))
        complete = counts['main_actual_updates'] == 100 if args.phase == 'main' else counts['recovery_extra_actual_updates'] == 2
        write(output/'receipt.json', dict(status='completed_and_stopped' if complete else 'incomplete_and_stopped',
            counts=counts, failures=0, calls=state.calls, method=args.method, phase=args.phase,
            process_actual_optimizer_steps=state.process_optimizer_steps,
            execution_commit=args.execution_commit, configuration_base_commit=auth['configuration_base_commit'],
            formal_training_authorized=False, artificial_probe_updates=0, frozen=frozen,
            upstream_data_gradient_after_first_seen=state.upstream_gradient_seen,
            upstream_parameter_update_after_first_seen=state.upstream_update_seen,
            upstream_required=args.method != 'B0', zero_final_layer_first_step_allowed=True,
            all_gradients_cleared=all(p.grad is None for p in state.params),
            opened_training_images=sorted(access.opened_images), development_images_read=0, sealed_test_images_read=0,
            denied_reads=access.denied, candidate_hashes=state.candidate_hashes, seconds=time.perf_counter()-started,
            no_success_rate_acceptance_target=True, no_tuning=True, bitwise_CUDA_claim=False))
    except BaseException as exc:
        write(output/'failure.json', dict(error=repr(exc), progress=progress.state_dict(),
            calls=None if state is None else state.calls, opened_training_images=sorted(access.opened_images),
            denied_reads=access.denied, action='stop; no implicit restart, extra updates, tuning or tolerance relaxation'))
        raise


if __name__ == '__main__':
    main()
