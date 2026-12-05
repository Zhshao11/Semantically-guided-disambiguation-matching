"""Offline eight-metric reporting. Reference geometry never enters inference.

NIM follows the user's explicit code convention: initial matches whose error
is STRICTLY below 3px, then exact target-coordinate deduplication. It is not
all possible GT correspondences and not a RANSAC-inlier count.
"""
import numpy as np


def common_filtered_correspondences(source, target, scores, valid0, valid1):
    """Same native256 common filter, BEFORE RANSAC and without GT."""
    from .os8044_reference.geomcore.evaluation import _mask_at as mask_at
    source, target, scores = np.asarray(source, float), np.asarray(target, float), np.asarray(scores, float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2 or scores.shape != (len(source),):
        raise ValueError('Expected Nx2/Nx2/N correspondences')
    keep = np.isfinite(source).all(-1) & np.isfinite(target).all(-1) & np.isfinite(scores) & (scores >= 0)
    keep &= ((source >= 0) & (source <= 255)).all(-1) & ((target >= 0) & (target <= 255)).all(-1)
    ix = np.flatnonzero(keep)
    if len(ix):
        keep[ix] &= mask_at(source[ix], valid0) & mask_at(target[ix], valid1)
    return source[keep].copy(), target[keep].copy(), scores[keep].copy(), np.flatnonzero(keep)


def _errors(source, target, matrix):
    matrix = np.asarray(matrix, float)
    if matrix.shape == (3, 3):
        matrix = matrix[:2]
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise ValueError('Finite affine reference required by offline metrics only')
    expected = source @ matrix[:, :2].T + matrix[:, 2]
    return np.linalg.norm(target - expected, axis=-1)


def matching_record(pair_id, initial_source, initial_target, initial_valid,
                    final_source, final_target, reference_matrix):
    """Initial stage is the immutable raw K4 bank for K4/H1.

    Both stages must use their registered validity/GT-free common input support.
    No reference-based filtering of model outputs is performed here. Every
    exported final match remains in the Precision denominator, including errors.
    Caller must preserve empty rows after inference failure.
    """
    a, b = np.asarray(initial_source, float), np.asarray(initial_target, float)
    mask = np.asarray(initial_valid, bool)
    source, target = np.asarray(final_source, float), np.asarray(final_target, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2 or mask.shape != (len(a),):
        raise ValueError('Initial Nx2/Nx2/N shape mismatch')
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2:
        raise ValueError('Final Nx2/Nx2 shape mismatch')
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('Final records require already common-filtered finite endpoints')
    legal = mask & np.isfinite(a).all(-1) & np.isfinite(b).all(-1)
    initial_error = _errors(a[legal], b[legal], reference_matrix)
    nim = len(np.unique(b[legal][initial_error < 3.], axis=0))
    error = _errors(source, target, reference_matrix)
    ncm3, ncm5 = int((error < 3.).sum()), int((error < 5.).sum())
    count = len(source)
    return dict(pair_id=pair_id, NIM3_target_unique=nim, final_match_count=count,
        NCM3=ncm3, NCM5=ncm5, Precision3_pct=100*ncm3/count if count else 0.,
        Precision5_pct=100*ncm5/count if count else 0.,
        Recall3_pct=100*ncm3/nim if nim else None,
        recall_status='defined' if nim else 'undefined_zero_NIM',
        recall_above_100=bool(nim and ncm3 > nim),
        initial_stage='raw_valid_K4_candidates', final_stage='native_selected_common_filtered_before_RANSAC',
        target_deduplication='exact_float64_coordinate_rows; no rounding or radius merging',
        correct_boundary='strict_less_than', missing_prediction=count == 0)


def summarize_matching(records, expected_ids):
    """Macro means preserve every planned pair; missing logs are an error."""
    expected = list(expected_ids)
    by_id = {r['pair_id']: r for r in records}
    if len(by_id) != len(records) or len(set(expected)) != len(expected) or set(by_id) != set(expected):
        raise ValueError('Missing/duplicate/unplanned pair records; cannot shrink denominator')
    if not expected:
        raise ValueError('Empty planned evaluation')
    rows = [by_id[k] for k in expected]
    recall = [r['Recall3_pct'] for r in rows if r['Recall3_pct'] is not None]
    nim = sum(r['NIM3_target_unique'] for r in rows)
    matches = sum(r['final_match_count'] for r in rows)
    n3, n5 = sum(r['NCM3'] for r in rows), sum(r['NCM5'] for r in rows)
    return dict(N=len(rows), NCM3=float(np.mean([r['NCM3'] for r in rows])),
        NCM5=float(np.mean([r['NCM5'] for r in rows])),
        Recall3_pct=float(np.mean(recall)) if recall else None,
        Recall_defined_pairs=len(recall), Recall_undefined_pairs=len(rows)-len(recall),
        Recall_above100_pairs=sum(r['recall_above_100'] for r in rows),
        Precision3_pct=float(np.mean([r['Precision3_pct'] for r in rows])),
        Precision5_pct=float(np.mean([r['Precision5_pct'] for r in rows])),
        empty_prediction_pairs=sum(r['final_match_count'] == 0 for r in rows),
        aggregation='NCM/Precision macro over all planned pairs; Recall macro over NIM>0, explicit defined/N',
        micro=dict(NCM3_total=n3, NCM5_total=n5, NIM3_total=nim, matches_total=matches,
            Recall3_pct=100*n3/nim if nim else None,
            Precision3_pct=100*n3/matches if matches else 0., Precision5_pct=100*n5/matches if matches else 0.))


def registration_columns(records, expected_ids):
    expected = list(expected_ids)
    by_id = {r['pair_id']: r for r in records}
    if len(by_id) != len(records) or set(by_id) != set(expected) or len(set(expected)) != len(expected) or not expected:
        raise ValueError('Missing/duplicate/unplanned registration rows')
    errors = []
    for key in expected:
        r = by_id[key]
        error = r.get('registration_rmse', r.get('rmse_px'))
        valid = r.get('evaluation_success', r.get('solved', False))
        if valid and (error is None or not np.isfinite(error) or error < 0):
            raise ValueError('Valid prediction needs finite nonnegative RMSE')
        if not valid and error is not None:
            raise ValueError('Failed prediction error must be null')
        errors.append(float(error) if valid else np.inf)
    finite = np.asarray(errors)[np.isfinite(errors)]
    return dict(SR_pct=100*sum(e < 5 for e in errors)/len(errors), SR_threshold_px=5., SR_boundary='strict_less_than',
        RMSE_pixel=float(finite.mean()) if len(finite) else None,
        RMSE_median_pixel=float(np.median(finite)) if len(finite) else None,
        RMSE_P90_pixel=float(np.quantile(finite, .9, method='linear')) if len(finite) else None,
        valid_pairs=len(finite), N=len(errors), RMSE_scope='mean of per-pair RMSE across all finite valid pairs, not success-only')


def parameter_inventory(model):
    """Unique tensor identities; include frozen teacher, exclude buffers/optimizer."""
    rows = [dict(name=n, shape=list(p.shape), numel=p.numel(), requires_grad=bool(p.requires_grad))
            for n, p in model.named_parameters(remove_duplicate=True)]
    total = sum(r['numel'] for r in rows)
    trainable = sum(r['numel'] for r in rows if r['requires_grad'])
    return dict(total=total, trainable=trainable, frozen=total-trainable, Params_M=total/1e6,
        scope='all unique deployed network parameters, including frozen teacher; no buffers', tensors=rows)


def matching_from_checkpoint(trace, reference_matrix):
    """B0--B3 optional observer bridge, AFTER existing common filtering.

    Uses actual terminal endpoints, never affine-generated virtual matches.
    Missing common-filter outcomes are refused rather than assumed true.
    The trace and inference do not receive reference_matrix.
    """
    a,b,keep,source,target=[],[],[],[],[]
    for row in trace['records']:
        for c in row['candidates']:
            a.append(row['source_xy']);b.append(c['raw_xy']);keep.append(row['source_valid'] and c['raw_valid'])
        terminal=row['final_correspondence']
        if terminal['present'] and terminal['eligible']:
            if 'common_filter_kept' not in terminal:
                raise ValueError('Existing common-filter outcome required; do not infer or run a new solver')
            if terminal['common_filter_kept']:
                source.append(terminal['source_xy']);target.append(terminal['target_xy'])
    return matching_record(trace['pair_id'],np.asarray(a).reshape(-1,2),np.asarray(b).reshape(-1,2),
        np.asarray(keep,bool),np.asarray(source).reshape(-1,2),np.asarray(target).reshape(-1,2),reference_matrix)
