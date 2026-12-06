"""B0–B3 real endpoint export BEFORE any native robust_affine final fit.

Model-internal soft/hard affine feedback and native correspondence eligibility
are preserved. A matrix is NEVER expanded into virtual correspondence targets.
No reference matrix is accepted by this inference/export API.
"""
import numpy as np

from .module_evaluation import Correspondences


METHODS = dict(B0='baseline_continue', B1='candidate_joint_support',
               B2='affine_higher_order_support', B3='refine_before_select')


def numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def validate_b3_contract(output, active, local):
    if local is None:
        raise ValueError('B3 requires actual frozen locator evidence')
    from .candidate_mechanisms import B3_LABEL_POLICY
    d = output['diagnostics']
    if d.get('active_candidate_contract') != B3_LABEL_POLICY:
        raise ValueError('B3 active label contract is missing')
    cv = numpy(active['candidate_valid']).astype(bool) & numpy(active['source_valid'])[..., None]
    if not np.array_equal(cv, numpy(local['candidate_valid_active'])) or not np.array_equal(cv, numpy(d['candidate_valid'])) or not np.array_equal(cv, numpy(d['candidate_valid_active'])):
        raise ValueError('B3 inference/locator eligibility differs')
    for xy in [local['candidate_xy_active'], d['candidate_xy_active']]:
        if not np.array_equal(numpy(active['candidate_xy']), numpy(xy)):
            raise ValueError('B3 active coordinates differ')
    if np.any(numpy(output['final_prob'])[..., :4]*~cv[:, None]):
        raise ValueError('Invalid B3 candidate has nonzero probability')
    return cv


def predicted_endpoint_export(method, output, raw, active, local, index, source_ids, candidate_ids,
                              *, localized=None, native_accepted=None):
    """Export actual chosen/reviewed/localized endpoints, no native solver.

    B0–B2: localized is the mature locator output from actual image features.
    B3: gather reviewed active endpoints, NEVER call a second locator.
    native_accepted is the original GT-free choose_after_refinement mask.
    Empty/invalid coarse output is explicitly empty, never affine(source).
    """
    if method not in METHODS:
        raise ValueError('Unknown method')
    if method == 'B3':
        validate_b3_contract(output, active, local)
    source = numpy(raw['source_xy'])[index].astype(np.float64)
    n = len(source)
    chosen = numpy(output['selected_candidate'])[index, 0].astype(int)
    chosen_valid = numpy(output['selected_valid'])[index, 0].astype(bool)
    source_valid = numpy(active['source_valid'])[index].astype(bool)
    ids = np.asarray(candidate_ids)
    if ids.shape != (n, 4) or len(source_ids) != n:
        raise ValueError('Raw candidate identities required')
    safe_choice = np.clip(chosen, 0, 3)
    identity = ids[np.arange(n), safe_choice].tolist()
    identity = [value if 0 <= slot < 4 else None for slot, value in zip(chosen, identity)]
    if not bool(numpy(output['hard_valid'])[index, 0]):
        return Correspondences(np.empty((0, 2)), np.empty((0, 2)), np.empty(0), np.empty(0, bool),
                               [], [], method, 'coarse_invalid_no_endpoints')
    if method == 'B3':
        target = numpy(active['candidate_xy'])[index, np.arange(n), safe_choice].astype(np.float64)
        quality = numpy(local['probability'])[index, np.arange(n), safe_choice].astype(np.float64)
        valid = numpy(active['candidate_valid'])[index, np.arange(n), safe_choice].astype(bool)
        valid &= chosen_valid & source_valid & (chosen >= 0) & (chosen < 4)
        stage = 'reviewed_active_selected_before_common_fit'
    else:
        if localized is None:
            raise ValueError('Actual mature locator endpoints required; matrix-generated targets forbidden')
        target, quality = np.asarray(localized['refined'], np.float64), np.asarray(localized['probability'], np.float64)
        valid = np.asarray(localized['valid'], bool) & chosen_valid & source_valid & (chosen >= 0) & (chosen < 4)
        stage = 'mature_localized_selected_before_common_fit'
    if native_accepted is None or np.shape(native_accepted) != (n,):
        raise ValueError('Original native eligibility mask required; cannot invent a filter')
    valid &= np.asarray(native_accepted, bool)
    result = Correspondences(source.copy(), target.copy(), quality.copy(), valid.copy(),
        list(source_ids), identity, method, stage, 'probability_identity')
    result.validate()
    return result


def extract_for_common_fit(method, output, raw, active, local, index, source_ids, candidate_ids,
                           refiner, maps, source_support, target_support, foundation, *, checkpoint_details=None,
                           localization_center='affine', capture_center_details=False):
    """Future tensor adapter: unchanged locator/selection, omit native final fit.

    This function is not called on real images in this delivery.
    """
    import torch
    from .four_branch_localization import refine_one_branch
    from .multicandidate_geometry import choose_after_refinement
    from .geometry import homogeneous
    if localization_center not in ('affine', 'selected_candidate'):
        raise ValueError('Unknown localization center policy')
    if localization_center != 'affine' and method != 'B2':
        raise ValueError('Selected-center comparison is registered only for B2')
    if method == 'B3':
        validate_b3_contract(output, active, local)
    valid_coarse = bool(output['hard_valid'][index, 0])
    n = raw['source_xy'].shape[1]
    if not valid_coarse:
        if checkpoint_details is not None:
            checkpoint_details.update(native_selection_status='internal_hard_affine_invalid', locator_forward_calls=0)
        return predicted_endpoint_export(method, output, raw, active, local, index, source_ids, candidate_ids)
    with torch.no_grad():
        source = active['source_xy'][index:index+1]
        matrix = output['affine_hard'][index, 0]
        if method == 'B3':
            choice = output['selected_candidate'][index, 0].clamp_min(0)
            rows = torch.arange(n, device=source.device)
            target = active['candidate_xy'][index, rows, choice].detach().cpu().numpy()
            eligibility = (output['selected_valid'][index, 0] & active['candidate_valid'][index, rows, choice]).cpu().numpy()
            quality = local['probability'][index, rows, choice].cpu().numpy()
            localized = None
        else:
            # These are query centers only, not exported target correspondences.
            centers = source[0] @ matrix[:, :2].T + matrix[:, 2]
            valid = output['selected_valid'][index, 0] & active['source_valid'][index]
            valid &= torch.isfinite(source[0]).all(-1) & torch.isfinite(centers).all(-1)
            # Query eligibility remains EXACTLY the original affine-center mask.
            # A replacement center changes observations, never the query budget.
            affine_centers = centers
            candidate_centers = None
            if localization_center == 'selected_candidate' or capture_center_details:
                choice = output['selected_candidate'][index, 0]
                rows = torch.arange(n, device=source.device)
                candidate_centers = raw['candidate_xy'][index, rows, choice.clamp(0, 3)]
                candidate_ok = (choice >= 0) & (choice < 4) & raw['candidate_valid'][index, rows, choice.clamp(0, 3)]
                candidate_ok &= torch.isfinite(candidate_centers).all(-1)
                if localization_center == 'selected_candidate':
                    if bool((valid & ~candidate_ok).any()):
                        raise ValueError('Selected identity/coordinate invalid: cannot preserve reference query eligibility')
                    centers = candidate_centers
            localized = refine_one_branch(refiner, {k: v[index:index+1] for k, v in maps.items()}, source, centers,
                valid, source_support[index:index+1], target_support[index:index+1], foundation['refiner']['chunk_queries'])
            target, eligibility, quality = localized['refined'], localized['valid'], localized['probability']
        selected = choose_after_refinement(source[0].cpu().numpy(), target[:, None], eligibility[:, None], quality[:, None],
            dict(matrices=[homogeneous(matrix.cpu().numpy())]), foundation['geometry'], foundation['refiner']['confidence_threshold'])
        if checkpoint_details is not None:
            checkpoint_details.update(native_selection_status=selected.get('reason', 'status_not_supplied'),
                local_valid=eligibility.copy(), quality_pass=quality >= foundation['refiner']['confidence_threshold'],
                native_accepted=selected['accepted'].copy(), locator_forward_calls=0 if method == 'B3' else None)
            if method != 'B3':
                checkpoint_details['query_centers'] = centers.detach().cpu().numpy().copy()
                for stage in ['stage4_active', 'stage2_active']:
                    if stage in localized:
                        checkpoint_details[stage] = localized[stage].copy()
                if capture_center_details:
                    checkpoint_details['localization_center'] = dict(
                        status='observed', policy=localization_center,
                        affine_centers=affine_centers.detach().cpu().numpy().copy(),
                        selected_candidate_centers=candidate_centers.detach().cpu().numpy().copy(),
                        actual_centers=centers.detach().cpu().numpy().copy(),
                        query_eligible=valid.cpu().numpy().copy(),
                        endpoint=target.copy(), quality=quality.copy(), valid=eligibility.copy(),
                        stage4_active=localized['stage4_active'].copy(),
                        stage2_active=localized['stage2_active'].copy(),
                        query_count=int(valid.sum()),
                        locator_forward_calls=(int(valid.sum())+foundation['refiner']['chunk_queries']-1)//foundation['refiner']['chunk_queries'],
                        coordinate_frame='original256_pixelcenters_xy', units='pixels',
                        coordinate_fallback=False, quality_source='this_localization_pass',
                        native_accepted=selected['accepted'].copy())
        return predicted_endpoint_export(method, output, raw, active, local, index, source_ids, candidate_ids,
                                         localized=localized, native_accepted=selected['accepted'])


class ModuleMethodAdapter:
    """Bind already supplied audited components; never loads/init weights here."""
    def __init__(self, method, wrapper, mature_locator, reference_config, foundation_config):
        if method not in METHODS or wrapper.generator.mechanism_config['method'] != METHODS[method]:
            raise ValueError('Method/code registration mismatch')
        self.method, self.wrapper, self.locator = method, wrapper, mature_locator
        self.reference, self.foundation = reference_config, foundation_config

    def _forward_tensors(self, optical_unit, sar_aug_unit, valid0, valid1, pair_ids,
                         *, execution_config, action, training):
        from .module_protocol import require_real_execution
        require_real_execution(execution_config, action)
        import torch
        from .affine_hypothesis_pool import stable_seed
        from .cardinality_control import native_grid_identity
        from .relation_foundation import frozen_relation_inputs
        from .local_refinement import frozen_pyramid
        from .candidate_mechanisms import mechanism_forward
        from .deferred_contracts import FeatureGeometry
        w = self.wrapper
        if not training and (any(m.training for m in w.modules()) or self.locator.training):
            raise ValueError('Evaluation requires all components in eval mode')
        if training and (not w.generator.training or not w.semantics.sar_adapter.training):
            raise ValueError('Training generator and SAR adapter modes must be explicit')
        frozen = [w.model, w.context, w.refiner, w.region_router, w.semantics.teacher, self.locator]
        for module in frozen:
            if module is not None and (any(m.training for m in module.modules()) or any(p.requires_grad for p in module.parameters())):
                raise ValueError('Frozen original components must stay eval/no_grad')
        if w.generator.config['semantics']['optical_input_range'] != 'minus_one_to_one':
            raise ValueError('This native adapter registers explicit unit_to_minus_one_to_one')
        if optical_unit.shape[1:] != (1, 256, 256) or sar_aug_unit.shape != optical_unit.shape:
            raise ValueError('Native256 single-band tensor input required')
        if not torch.isfinite(optical_unit).all() or not torch.isfinite(sar_aug_unit).all() or optical_unit.min()<0 or optical_unit.max()>1 or sar_aug_unit.min()<0 or sar_aug_unit.max()>1:
            raise ValueError('Registered input range is gray[0,1]')
        with torch.no_grad():
            optical, sar = optical_unit*2-1, sar_aug_unit*2-1
            pyramid = frozen_pyramid(w.model, optical, sar)
            source_support = valid0[:, None] if valid0.ndim == 3 else valid0
            target_support = valid1[:, None] if valid1.ndim == 3 else valid1
            banks = [frozen_relation_inputs(w.model, w.context, pyramid, w.projection, source_support,
                target_support, name, pair_ids, {}, w.region_router)[0] for name in ['A', 'R']]
            policy = self.reference['candidate_policy']
            choose = torch.tensor([stable_seed(policy['choice_seed'], pid,
                dict(namespace='generator_choice', **policy['context']))/2**64 < policy['A_probability'] for pid in pair_ids], device=optical.device)
            x = {k: v for k, v in banks[0].items() if k not in ['sample_ids', 'sampling_context']}
            for key in ['candidate_xy', 'candidate_logits', 'candidate_features', 'candidate_valid']:
                x[key] = torch.where(choose.reshape(len(choose), *([1]*(banks[0][key].ndim-1))), banks[0][key], banks[1][key])
            maps = self.locator.project(pyramid)
            ids = native_grid_identity(x)
        with torch.set_grad_enabled(training):
            fields = w.semantics(optical, pyramid['sar8'], source_support, target_support,
                FeatureGeometry((256, 256), (32, 32), (8., 8.), (3.5, 3.5)))
            out, active, local = mechanism_forward(w.generator, x, semantic_fields=fields, refiner=self.locator,
                maps=maps, pyramid=pyramid, source_support=source_support, target_support=target_support,
                chunk=self.foundation['refiner']['chunk_queries'])
        return dict(output=out, raw=x, active=active, local=local, fields=fields, maps=maps, ids=ids,
                    source_support=source_support, target_support=target_support)

    def predict_tensors(self, optical_unit, sar_aug_unit, valid0, valid1, pair_ids,
                        *, execution_config, action='module_val', checkpoint_sink=None, checkpoint_arrays=False):
        """Future authorized inference, gray[0,1] and support only; NO GT argument."""
        if action not in ['module_val', 'module_test', 'engineering_zero']:
            raise ValueError('Inference action must be registered')
        item = self._forward_tensors(optical_unit, sar_aug_unit, valid0, valid1, pair_ids,
                                     execution_config=execution_config, action=action, training=False)
        packets = []
        for i in range(len(pair_ids)):
            details = None if checkpoint_sink is None else {}
            packet = extract_for_common_fit(self.method, item['output'], item['raw'], item['active'], item['local'], i,
                item['ids']['source_ids'][i].tolist(), item['ids']['candidate_ids'][i].tolist(), self.locator, item['maps'],
                item['source_support'], item['target_support'], self.foundation, checkpoint_details=details)
            packets.append(packet)
            if checkpoint_sink is not None:
                from .candidate_mechanism_checkpoints import mechanism_checkpoints
                checkpoint_sink.append(mechanism_checkpoints(self.method, item['output'], item['raw'], item['active'],
                    item['local'], dict(sample_ids=pair_ids, source_ids=item['ids']['source_ids'].tolist(),
                    candidate_ids=item['ids']['candidate_ids'].tolist()), i, packet=packet, postselection=details,
                    enabled=True, export_arrays=checkpoint_arrays))
        return packets

    def training_loss(self, optical_unit, sar_aug_unit, valid0, valid1, pair_ids, A_forward,
                      *, execution_config):
        """Same five native losses. GT enters ONLY after GT-free generation."""
        item = self._forward_tensors(optical_unit, sar_aug_unit, valid0, valid1, pair_ids,
                                     execution_config=execution_config, action='training', training=True)
        import torch
        from .coarse import supervision_geometry, sample_support
        from .four_branch_geometry import control_grid, project
        from .candidate_mechanisms import mechanism_loss, B3_LABEL_POLICY
        from .four_branch_smoke_audit import has_supervision
        cfg = self.wrapper.generator.config
        with torch.no_grad():
            controls = control_grid((256, 256), item['raw']['source_xy'], cfg['module']['control_grid'])
            truth = project(A_forward[:, :2][:, None], controls)[:, 0]
            valid = sample_support(item['source_support'], controls, (256, 256)) & sample_support(item['target_support'], truth, (256, 256))
            supervised = supervision_geometry(A_forward, self.wrapper.model.source_pixel_xy, self.wrapper.model.target_pixel_xy,
                cfg['loss']['positive_radius_px'], image_hw=(256, 256), source_support=item['source_support'],
                target_support=item['target_support'])['supervised']
        total, detail = mechanism_loss(item['output'], item['active'], A_forward, supervised, controls, valid, cfg['loss'],
            method=METHODS[self.method], label_policy=B3_LABEL_POLICY if self.method=='B3' else None, semantic_fields=item['fields'])
        return total, detail, has_supervision(detail, cfg['loss'])
