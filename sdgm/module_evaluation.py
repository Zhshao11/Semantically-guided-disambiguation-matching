"""Module-v3 common correspondence geometry and independent full-denominator metrics.

Pure NumPy/OpenCV, no models, images on disk, weights or optimizer. GT is
accepted ONLY by evaluate_pair, never correspondence filtering or estimation.
"""
from collections import Counter
from dataclasses import dataclass
import threading

import cv2
import numpy as np

from .os8044_reference.geomcore.geometry import as_homogeneous, transform_points, valid_pixel_centers
from .os8044_reference.geomcore.evaluation import fixed_synthetic_probes


CV_RNG_LOCK = threading.Lock()
BACKEND = dict(ransacReprojThreshold=3., maxIters=5000, confidence=.999, refineIters=10)
FAILURES = ('inference_failure', 'geometry_estimation_failure', 'missing_or_invalid_evaluation_output')


@dataclass
class Correspondences:
    source_xy: np.ndarray
    target_xy: np.ndarray
    scores: np.ndarray
    eligible: np.ndarray
    source_ids: list
    candidate_ids: list
    method: str
    stage: str
    score_conversion: str = 'probability_identity'

    def validate(self):
        n = len(self.source_xy)
        score_shape_ok = np.shape(self.scores) == (n,) or (self.scores is None and self.score_conversion == 'constant_one_missing')
        if np.shape(self.source_xy) != (n, 2) or np.shape(self.target_xy) != (n, 2) or not score_shape_ok or np.shape(self.eligible) != (n,):
            raise ValueError('Correspondence array shape mismatch')
        if len(self.source_ids) != n or len(self.candidate_ids) != n:
            raise ValueError('Missing provenance identities')
        if np.asarray(self.eligible).dtype != np.bool_:
            raise ValueError('Explicit boolean eligibility required')


def convert_scores(scores, count, policy):
    if policy == 'constant_one_missing':
        if scores is not None:
            raise ValueError('Constant score only for registered scoreless output')
        return np.ones(count, np.float64)
    value = np.asarray(scores, np.float64)
    if value.shape != (count,):
        raise ValueError('Score shape mismatch')
    if policy == 'probability_identity':
        finite = value[np.isfinite(value)]
        if ((finite < 0) | (finite > 1)).any():
            raise ValueError('Probability conversion cannot silently accept raw logits')
        return value
    if policy == 'registered_logit_sigmoid':
        # Preserve nonfinite inputs so common finite filtering rejects them.
        result = value.copy()
        keep = np.isfinite(value)
        result[keep] = np.exp(-np.logaddexp(0., -value[keep]))
        return result
    raise ValueError('Unregistered score conversion')


def restore_correspondences(packet, P_source, P_target):
    """P maps original pixel centers to actual method input centers."""
    packet.validate()
    def restore(points, matrix):
        inv = np.linalg.inv(as_homogeneous(matrix))
        # Preserve bad endpoint rows for the common finite filter to reject.
        return np.asarray(points, np.float64) @ inv[:2, :2].T + inv[:2, 2]
    return Correspondences(restore(packet.source_xy, P_source), restore(packet.target_xy, P_target),
        None if packet.scores is None else np.asarray(packet.scores, np.float64).copy(), np.asarray(packet.eligible, bool).copy(),
        list(packet.source_ids), list(packet.candidate_ids), packet.method, packet.stage, packet.score_conversion)


def restore_transform(matrix, P_source, P_target):
    return (np.linalg.inv(as_homogeneous(P_target)) @ as_homogeneous(matrix) @ as_homogeneous(P_source))[:2]


def feature_centers(indices, stride_xy, first_center_xy):
    """Explicit centers, e.g. stride8 center3.5; no universal half-pixel shift."""
    return np.asarray(indices, np.float64)*np.asarray(stride_xy)+np.asarray(first_center_xy)


def mask_at(points, mask):
    p = np.asarray(points, np.float64)
    if np.shape(mask) != (256, 256):
        raise ValueError('Native256 support required')
    if not len(p):
        return np.empty(0, bool)
    sampled = cv2.remap(np.asarray(mask, np.float32), p[:, 0].astype(np.float32)[:, None],
        p[:, 1].astype(np.float32)[:, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return sampled[:, 0] > .999


def estimate_common(packet, valid0, valid1):
    """Predicted real endpoints only. No A_forward/GT or native fit accepted."""
    packet.validate()
    source, target = np.asarray(packet.source_xy, np.float64), np.asarray(packet.target_xy, np.float64)
    scores = convert_scores(packet.scores, len(source), packet.score_conversion)
    keep = np.asarray(packet.eligible, bool).copy()
    keep &= np.isfinite(source).all(-1) & np.isfinite(target).all(-1) & np.isfinite(scores)
    finite_indices = np.flatnonzero(keep)
    keep[finite_indices] &= valid_pixel_centers(source[finite_indices], 256, 256) & valid_pixel_centers(target[finite_indices], 256, 256) & (scores[finite_indices] >= 0.)
    ix = np.flatnonzero(keep)
    keep[ix] &= mask_at(source[ix], valid0) & mask_at(target[ix], valid1)
    indices = np.flatnonzero(keep)
    result = dict(success=False, status=None, matrix=None, inliers=0, matches=len(source),
        filtered_matches=len(indices), kept_indices=indices.tolist(), inlier_indices=[], backend_attempted=False,
        solver='cv2.estimateAffine2D_full_affine', parameters=dict(BACKEND), rng_seed=20261125,
        coordinate_dtype='float64', solver_input_dtype='float32', numpy_version=np.__version__, opencv_version=cv2.__version__)
    if len(indices) < 3:
        result['status'] = 'empty_correspondences' if not len(source) else 'insufficient_filtered_correspondences'
        return result
    if np.linalg.matrix_rank(source[indices]-source[indices].mean(0)) < 2:
        result['status'] = 'degenerate_source_rank'
        return result
    result['backend_attempted'] = True
    # OpenCV's RNG is process-global; serialize reset+fit, never racing threads.
    with CV_RNG_LOCK:
        cv2.setRNGSeed(20261125 % (2**31-1))
        try:
            matrix, inliers = cv2.estimateAffine2D(source[indices].astype(np.float32), target[indices].astype(np.float32),
                                                 method=cv2.RANSAC, **BACKEND)
        except cv2.error:
            result['status'] = 'opencv_estimation_failure'
            return result
    try:
        matrix = as_homogeneous(matrix)[:2]
    except (ValueError, TypeError):
        result['status'] = 'invalid_or_rank_deficient_affine'
        return result
    if inliers is None or len(inliers) != len(indices):
        result['status'] = 'missing_inlier_mask'
        return result
    accepted = indices[np.asarray(inliers).reshape(-1).astype(bool)]
    result.update(inliers=len(accepted), inlier_indices=accepted.tolist())
    if len(accepted) < 6:
        result['status'] = 'fewer_than_six_inliers'
        return result
    result.update(success=True, status='estimated', matrix=matrix.tolist())
    return result


def evaluate_pair(pair_id, parent_group, estimate, A_forward, valid0, valid1, *, inference_success=True):
    """Every planned pair yields a row, even missing inference/reference/output."""
    row = dict(pair_id=pair_id, parent_group=parent_group, inference_success=inference_success,
        estimation_success=bool(estimate and estimate.get('success')), evaluation_success=False,
        num_evaluation_points=0, registration_rmse=None, SR3=False, SR5=False,
        failure_stage=None, failure_reason=None, complete=True, resource_proxy='not_measured')
    try:
        source, target = fixed_synthetic_probes(A_forward, optical_mask=valid0, sar_aug_mask=valid1)
    except (ValueError, TypeError, np.linalg.LinAlgError):
        row.update(failure_stage='missing_or_invalid_evaluation_output', failure_reason='invalid_reference', complete=False)
        return row
    row['num_evaluation_points'] = len(source)
    if not len(source):
        row.update(failure_stage='missing_or_invalid_evaluation_output', failure_reason='no_valid_reference_probes', complete=False)
        return row
    if not inference_success:
        row.update(failure_stage='inference_failure', failure_reason='inference_failed')
        return row
    if estimate is None:
        row.update(failure_stage='missing_or_invalid_evaluation_output', failure_reason='missing_output', complete=False)
        return row
    if not estimate.get('success'):
        row.update(failure_stage='geometry_estimation_failure', failure_reason=estimate.get('status', 'unknown_estimation_failure'))
        return row
    try:
        # Probe selection depends ONLY on reference+input support, never predictions.
        pred = transform_points(source, estimate['matrix'])
        error = float(np.sqrt(np.mean(np.sum((pred-target)**2, axis=-1))))
        if not np.isfinite(error):
            raise ValueError('Nonfinite prediction error')
    except (ValueError, TypeError, KeyError):
        row.update(failure_stage='missing_or_invalid_evaluation_output', failure_reason='invalid_prediction')
        return row
    row.update(evaluation_success=True, registration_rmse=error, SR3=error < 3., SR5=error < 5.)
    return row


def complete_records(records, expected):
    """Do not let absent outputs reduce N. expected maps pair ID to parent group."""
    by_id = {}
    for r in records:
        pid = r['pair_id']
        if pid in by_id or pid not in expected or r['parent_group'] != expected[pid]:
            raise ValueError('Duplicate/unplanned/wrong-group evaluation row')
        by_id[pid] = r
    result = []
    for pid, group in expected.items():
        result.append(by_id.get(pid, dict(pair_id=pid, parent_group=group, inference_success=False,
            estimation_success=False, evaluation_success=False, num_evaluation_points=0, registration_rmse=None,
            SR3=False, SR5=False, failure_stage='missing_or_invalid_evaluation_output', failure_reason='missing_pair_record', complete=False)))
    return result


def errors_of(records):
    errors = []
    for r in records:
        e = r['registration_rmse']
        if e is not None and (not np.isfinite(e) or e < 0 or not r['evaluation_success']):
            raise ValueError('Invalid error: failures must store null')
        if e is None and r['evaluation_success']:
            raise ValueError('Success without an error')
        if (e is None and r.get('failure_stage') not in FAILURES) or (e is not None and r.get('failure_stage') is not None):
            raise ValueError('Each failed pair needs exactly one registered failure category')
        errors.append(np.inf if e is None else e)
    return np.asarray(errors)


def bootstrap_values(records, samples=None, repeats=2000, seed=20261204):
    groups = sorted({r['parent_group'] for r in records})
    counts = np.array([sum(r['parent_group'] == g for r in records) for g in groups])
    errors = errors_of(records)
    success = np.array([sum(r['parent_group'] == g and e < 5 for r, e in zip(records, errors)) for g in groups])
    if samples is None:
        samples = np.random.default_rng(seed).integers(0, len(groups), size=(repeats, len(groups)))
    values = success[samples].sum(-1)/counts[samples].sum(-1)
    return values, samples


def summarize(records, expected, expected_groups=None):
    records = complete_records(records, expected)
    if not records:
        raise ValueError('No planned pairs')
    group_count = len(set(expected.values()))
    if expected_groups is not None and group_count != expected_groups:
        raise ValueError('Unexpected parent group count')
    errors = errors_of(records)
    finite = errors[np.isfinite(errors)]
    values, _ = bootstrap_values(records)
    failures = Counter(r['failure_stage'] for r in records if r['failure_stage'])
    return dict(N=len(records), valid_count=len(finite), SR5=float((errors < 5).mean()), SR3=float((errors < 3).mean()),
        SR5_successes=int((errors < 5).sum()), SR3_successes=int((errors < 3).sum()),
        SR5_CI95=np.quantile(values, [.025, .975], method='linear').tolist(),
        rmse_median=float(np.median(finite)) if len(finite) else None,
        rmse_P90=float(np.quantile(finite, .9, method='linear')) if len(finite) else None,
        failure_counts={stage: failures[stage] for stage in FAILURES}, complete=all(r['complete'] for r in records),
        bootstrap=dict(groups=group_count, repeats=2000, seed=20261204, rng='default_rng', group_order='lexicographic', quantile='linear'),
        resources='not_measured', auxiliary='not_measured', AUC='not_measured')


def paired_change(method, baseline, expected):
    a, b = complete_records(method, expected), complete_records(baseline, expected)
    ea, eb = errors_of(a), errors_of(b)
    av, samples = bootstrap_values(a)
    bv, _ = bootstrap_values(b, samples=samples)
    return dict(N=len(a), gained_SR5=int(((ea < 5) & ~(eb < 5)).sum()), lost_SR5=int((~(ea < 5) & (eb < 5)).sum()),
        delta_SR5=float((ea < 5).mean()-(eb < 5).mean()), delta_SR3=float((ea < 3).mean()-(eb < 3).mean()),
        delta_SR5_CI95=np.quantile(av-bv, [.025, .975], method='linear').tolist(),
        bootstrap_reuses_identical_group_samples=True,
        per_pair_changes=[dict(pair_id=x['pair_id'], parent_group=x['parent_group'],
            method_RMSE=x['registration_rmse'], B0_RMSE=y['registration_rmse'],
            delta_RMSE=ex-ey if np.isfinite(ex) and np.isfinite(ey) else None,
            gained_SR5=bool(ex < 5 and not ey < 5), lost_SR5=bool(not ex < 5 and ey < 5))
            for x, y, ex, ey in zip(a, b, ea, eb)])


def registered_summary(records, bundle, role, context):
    """Main-table entry: never mix native/legacy/seen-base records into strict."""
    if role not in ['module_val', 'module_test'] or context.get('role') != role:
        raise ValueError('Module validation/test role required')
    if context.get('track') != 'strict_module_holdout' or context.get('initialization_admitted') is not True:
        raise PermissionError('Strict main table requires admitted initialization')
    if context.get('geometry_track') != 'predicted_correspondences_then_common_full_affine':
        raise ValueError('Native system outputs require a separate table')
    if context.get('evaluation_instances_sha256') != bundle.hashes['subsets/evaluation_instances.json']:
        raise ValueError('Saved evaluation instance identity differs')
    for key in ['protocol_sha256', 'budget_sha256', 'shared_initialization_sha256', 'training_seed', 'common_geometry_sha256', 'method_id']:
        if not context.get(key):
            raise ValueError('Missing comparison context: '+key)
    from .module_protocol import canonical
    if context['protocol_sha256'] != bundle.hashes['OSdataset_256模块验证配置_v3.json'] or context['common_geometry_sha256'] != canonical(bundle.config['common_geometry']):
        raise ValueError('Result protocol/common geometry is not the bound v3 contract')
    if context['training_seed'] != 20261204 or context['method_id'] not in ['B0', 'B1', 'B2', 'B3']:
        raise ValueError('Unregistered first-round seed or method')
    expected = {r['pair_id']: bundle.groups[r['pair_id']] for r in bundle.roles[role]}
    return summarize(records, expected, expected_groups={'module_val': 44, 'module_test': 78}[role])


def bind_pair_record(record, *, experiment_id, method_id, code_version, checkpoint_hash,
                     input_hash, reference_hash, module_role, subset_hash):
    """Attach auditable identities AFTER inference/evaluation, never as features."""
    if method_id not in ['B0', 'B1', 'B2', 'B3'] or module_role not in ['module_val', 'module_test']:
        raise ValueError('Unregistered method/role')
    if not all([experiment_id, code_version, checkpoint_hash, input_hash, reference_hash, subset_hash]):
        raise ValueError('Missing per-pair provenance')
    return dict(record, experiment_id=experiment_id, method_id=method_id, code_version=code_version,
        checkpoint_hash=checkpoint_hash, input_hash=input_hash, reference_hash=reference_hash,
        module_role=module_role, parent_original_split='train', module_subset_hash=subset_hash,
        initialization_exposure_track='strict_module_holdout', optional_match_count=None,
        optional_inlier_count=None, resources='not_measured')


def registered_paired_change(method_rows, baseline_rows, bundle, role, method_context, baseline_context):
    registered_summary(method_rows, bundle, role, method_context)
    registered_summary(baseline_rows, bundle, role, baseline_context)
    if baseline_context['method_id'] != 'B0':
        raise ValueError('Same-budget B0 reference required')
    for key in ['role', 'track', 'geometry_track', 'evaluation_instances_sha256', 'protocol_sha256',
                'budget_sha256', 'shared_initialization_sha256', 'training_seed', 'common_geometry_sha256']:
        if method_context[key] != baseline_context[key]:
            raise ValueError('Incomparable paired context: '+key)
    expected = {r['pair_id']: bundle.groups[r['pair_id']] for r in bundle.roles[role]}
    return paired_change(method_rows, baseline_rows, expected)
