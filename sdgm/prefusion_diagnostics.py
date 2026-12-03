"""Pure offline geometry/set diagnostics. No model, selector, fitting or fusion."""
import numpy as np


BRANCH_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def project(matrix, xy):
    a = np.asarray(matrix, dtype=np.float64)
    return np.asarray(xy, dtype=np.float64) @ a[..., :2, :2].T + a[..., :2, 2]


def sample_coordinates(xy, stride, offset, feature_hw):
    """Actual strided feature centers, align_corners=False; no image resize."""
    index = (np.asarray(xy, float) - np.asarray(offset)) / np.asarray(stride)
    return index, 2 * (index + .5) / np.asarray(feature_hw)[::-1] - 1


def distribution(values):
    a = np.asarray([v for v in values if v is not None], float)
    if not np.isfinite(a).all():
        raise ValueError('nonfinite input must have an explicit missing reason')
    if not a.size:
        return dict(n=0, mean=None, p25=None, median=None, p75=None, p90=None, sum=None)
    return dict(n=int(a.size), mean=float(a.mean()),
                **dict(zip(('p25', 'median', 'p75', 'p90'), np.percentile(a, [25, 50, 75, 90]).tolist())),
                sum=float(a.sum()))


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def transform_diagnostics(matrices, valid, controls, control_valid, gt, nearzero=1e-6):
    controls = np.asarray(controls)[np.asarray(control_valid, bool)]
    truth = project(gt, controls)
    errors, vectors, reasons = [], [], []
    for matrix, ok in zip(matrices, valid):
        reason = ('invalid_transform' if not ok else 'nonfinite_transform'
                  if not np.isfinite(matrix).all() else 'empty_public_control_domain'
                  if not len(controls) else 'GT_unavailable' if not np.isfinite(truth).all() else None)
        e = project(matrix, controls) - truth if reason is None else None
        errors.append(float(np.sqrt(np.square(e).sum(-1).mean())) if e is not None else None)
        vectors.append(e)
        reasons.append(reason)
    distances, cosines, distance_reasons, cosine_reasons = [], [], [], []
    for h, g in BRANCH_PAIRS:
        reason = reasons[h] or reasons[g]
        distances.append(None if reason else float(np.sqrt(np.square(vectors[h] - vectors[g]).sum(-1).mean())))
        distance_reasons.append(reason)
        cr = reason or ('nearzero_GT_error' if min(errors[h], errors[g]) <= nearzero else None)
        cosine_reasons.append(cr)
        cosines.append(None if cr else float(np.clip(np.vdot(vectors[h], vectors[g]) /
                        (np.linalg.norm(vectors[h]) * np.linalg.norm(vectors[g])), -1, 1)))
    success = [e is not None and e <= 3 for e in errors]
    return dict(rmse=errors, missing_reason=reasons, success=success, success_slots=sum(success),
                branch_pairs=[[h+1, g+1] for h, g in BRANCH_PAIRS], projection_difference=distances,
                projection_difference_missing_reason=distance_reasons, error_cosine=cosines,
                error_cosine_missing_reason=cosine_reasons)


def canonicalize(ids, source_xy, targets, localization_valid, fit_eligible, backend_inlier, q):
    """Join by exact explicit ID. Identical duplicates collapse; conflicts fail."""
    ids = np.asarray(ids)
    arrays = [np.asarray(source_xy), np.asarray(targets), np.asarray(localization_valid),
              np.asarray(fit_eligible), np.asarray(backend_inlier), np.asarray(q)]
    # Point dimension is zero for source/Q and one for branch arrays.
    axes = [0, 1, 1, 1, 1, 0]
    chosen = []
    for sid in np.unique(ids):
        positions = np.flatnonzero(ids == sid)
        first = int(positions[0]); chosen.append(first)
        for other in positions[1:]:
            for a, axis in zip(arrays, axes):
                if not np.array_equal(np.take(a, first, axis), np.take(a, other, axis), equal_nan=True):
                    raise ValueError('conflicting duplicate source ID: '+str(sid))
    return (ids[chosen], *(np.take(a, chosen, axis) for a, axis in zip(arrays, axes)))


def support_statistics(correct, usable, support, cells, q, success):
    support = np.asarray(support, bool)
    c = correct & support[None]; v = usable & support[None]
    n = int(support.sum()); qn = int(q.sum()); union = c.any(0)
    counts = c.sum(1).astype(int); valid_counts = v.sum(1).astype(int)
    loss = [int((union & ~np.delete(c, h, axis=0).any(0)).sum()) for h in range(4)]
    qc = set(cells[q].tolist())
    sets = [set(cells[ch].tolist()) for ch in c]
    uc = set().union(*sets)
    cell_loss = [len(uc - set().union(*(sets[g] for g in range(4) if g != h))) for h in range(4)]
    failed = ~np.asarray(success, bool)
    sc = c[~failed].any(0) if (~failed).any() else np.zeros_like(union)
    fc = c[failed].any(0) if failed.any() else np.zeros_like(union)
    all_failed = bool(failed.all())
    successful_cells = set(cells[sc].tolist())
    failed_cells = set(cells[fc].tolist())
    return dict(available=True, support_size=n, q_size=qn,
                valid_count=valid_counts.tolist(), correct_count=counts.tolist(),
                correct_valid_precision=[ratio(a, b) for a, b in zip(counts, valid_counts)],
                correct_support_coverage=[ratio(a, n) for a in counts],
                correct_q_coverage=[ratio(a, qn) for a in counts],
                union_correct=int(union.sum()), gain=int(union.sum()-counts.max()), leave_out_loss=loss,
                correct_multiplicity=np.bincount(c[:, support].sum(0), minlength=5).tolist(),
                q_cells=len(qc), correct_cells=list(map(len, sets)), union_cells=len(uc),
                cell_coverage=[ratio(len(s), len(qc)) for s in sets], union_cell_coverage=ratio(len(uc), len(qc)),
                cell_gain=len(uc)-max(map(len, sets)), leave_out_cell_loss=cell_loss,
                failed_branch_correct=[int(counts[h]) if failed[h] else None for h in range(4)],
                failed_branch_unique=[loss[h] if failed[h] else None for h in range(4)],
                failed_branch_unique_cells=[cell_loss[h] if failed[h] else None for h in range(4)],
                failed_addition_to_success=None if all_failed else int((fc & ~sc).sum()),
                failed_cell_addition_to_success=None if all_failed else len(failed_cells-successful_cells),
                failed_addition_missing_reason='no_successful_branch' if all_failed else None,
                all_failed_union_correct=int(fc.sum()) if all_failed else None,
                all_failed_union_cells=len(failed_cells) if all_failed else None,
                empty_ratio_reason='empty_support' if not n else None)


def correspondence_diagnostics(ids, source_xy, targets, localization_valid, fit_eligible,
                               backend_inlier, q, gt, success, radius=3., image_hw=(256, 256)):
    ids, xy, y, loc, fit, inlier, q = canonicalize(ids, source_xy, targets, localization_valid,
                                                 fit_eligible, backend_inlier, q)
    q = q.astype(bool); loc = loc.astype(np.int8); fit = fit.astype(np.int8); inlier = inlier.astype(np.int8)
    if not all(np.isin(a, [-1, 0, 1]).all() for a in (loc, fit, inlier)):
        raise ValueError('flags must be tri-state -1/0/1')
    truth = project(gt, xy)
    gt_ok = np.isfinite(truth).all(-1)
    if (q & ~gt_ok).any():
        raise ValueError('Q contains GT-unavailable point')
    finite = np.isfinite(y).all(-1)
    usable = (loc == 1) & finite & q[None]
    error = np.linalg.norm(y-truth[None], axis=-1)
    error[~usable] = np.nan
    correct = usable & (error <= radius)
    cells = (np.clip(np.floor(xy[:, 1]/image_hw[0]*8), 0, 7).astype(int)*8 +
             np.clip(np.floor(xy[:, 0]/image_hw[1]*8), 0, 7).astype(int))
    unknown_loc = bool(((loc == -1) & q[None]).any())
    if unknown_loc:
        supports = {key:dict(available=False, missing_reason='unknown_localization_valid') for key in ['common','union']}
    else:
        supports = {key:support_statistics(correct, usable, domain, cells, q, success)
                    for key, domain in [('common', usable.all(0)), ('union', usable.any(0))]}
    secondary = {}
    for key, mask in [('fit_eligible', fit), ('backend_inlier', inlier)]:
        secondary[key] = (dict(available=False, missing_reason='unknown_'+key)
                          if ((mask == -1)&q[None]).any() or unknown_loc else
                          support_statistics(correct & (mask==1), usable & (mask==1),
                                             (usable & (mask==1)).any(0), cells, q, success))
    conflict = []
    raw_conflicts = {}
    for h, g in BRANCH_PAIRS:
        both = usable[h] & usable[g]
        delta = np.linalg.norm(y[h]-y[g], axis=-1)
        classes = dict(both_correct=both&correct[h]&correct[g],
                       one_correct=both&(correct[h]^correct[g]),
                       both_wrong=both&~correct[h]&~correct[g])
        conflict.append({key:distribution(delta[mask]) for key, mask in classes.items()})
        for key, mask in classes.items():
            raw_conflicts[f'{h+1}_{g+1}_{key}'] = delta[mask]
    # State codes retain missing/invalid/GT-unavailable distinctions.
    state = np.full(loc.shape, 4, np.int8)  # 4: outside fixed Q / GT unevaluable
    state[:, q] = 0                        # 0: localization invalid
    state[(loc == -1)&q[None]] = -1        # -1: unknown validity
    state[(loc == 1)&~finite&q[None]] = 5  # 5: missing/nonfinite target
    state[usable & ~correct] = 1           # 1: valid but incorrect
    state[correct] = 2                     # 2: correct within radius
    point = dict(source_id=ids, source_xy=xy, target_xy=y, q=q, localization_valid=loc,
                 fit_eligible=fit, backend_inlier=inlier, point_error=error, correct=correct,
                 point_state=state, cells=cells)
    return dict(q_size=int(q.sum()), q_cells=int(np.unique(cells[q]).size),
                localization_valid_count=usable.sum(1).tolist(),
                state_counts=[{str(k):int((a==k).sum()) for k in [-1,0,1,2,4,5]} for a in state],
                unknown_fit_count=(fit==-1).sum(1).tolist(), unknown_inlier_count=(inlier==-1).sum(1).tolist(),
                q_correct_multiplicity=np.bincount(correct[:,q].sum(0),minlength=5).tolist(),
                supports=supports, secondary=secondary, conflict=conflict), point, raw_conflicts


def group_bootstrap_weights(groups, replicates=2000, seed=2026112904):
    names, inverse = np.unique(groups, return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, len(names), (replicates, len(names)))
    counts = np.zeros((replicates, len(names)), np.int32)
    for row, draw in zip(counts, draws):
        row[:] = np.bincount(draw, minlength=len(names))
    return names, draws, counts[:, inverse]


def bootstrap_mean(values, weights):
    values = np.asarray([np.nan if v is None else v for v in values], float)
    ok = np.isfinite(values); denominators = weights[:,ok].sum(1)
    estimates = np.divide(weights[:,ok] @ values[ok], denominators,
                          out=np.full(len(weights), np.nan), where=denominators>0)
    finite = estimates[np.isfinite(estimates)]
    return dict(mean=float(values[ok].mean()) if ok.any() else None,
                ci95=np.percentile(finite, [2.5,97.5]).tolist() if len(finite) else None,
                available_pairs=int(ok.sum()), valid_replicates=int(len(finite)))
