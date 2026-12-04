"""Full-denominator registration metrics and paired parent-group bootstrap."""
import numpy as np


def summarize(records, bootstrap=2000, seed=20261204):
    if not records:
        raise ValueError('Empty evaluation')
    errors = np.array([r['rmse_px'] if r['rmse_px'] is not None else np.inf for r in records])
    if np.isnan(errors).any():
        raise ValueError('NaN error must be recorded as a failure')
    valid = errors[np.isfinite(errors)]
    result = dict(pairs=len(records), valid_pairs=len(valid),
        rmse_median_px=float(np.median(valid)) if len(valid) else None,
        rmse_p90_px=float(np.quantile(valid, .9, method='linear')) if len(valid) else None,
        AUC_RMSE_at_10=float(np.maximum(0, 1 - errors / 10).mean()),
        inference_failures=sum(not r['inference_success'] for r in records),
        estimation_failures=sum(r['inference_success'] and not r['solved'] for r in records))
    for threshold in [3, 5]:
        result[f'SR{threshold}'] = float((errors < threshold).mean())
        result[f'success_count_at_{threshold}'] = int((errors < threshold).sum())
    if bootstrap:
        groups = sorted({r['parent_group'] for r in records})
        indices = {g: i for i, g in enumerate(groups)}
        n = np.zeros(len(groups))
        success = np.zeros(len(groups))
        for r, e in zip(records, errors):
            index = indices[r['parent_group']]
            n[index] += 1
            success[index] += e < 5
        rng = np.random.default_rng(seed)
        samples = rng.integers(0, len(groups), size=(bootstrap, len(groups)))
        values = success[samples].sum(1) / n[samples].sum(1)
        result.update(SR5_CI95=np.quantile(values, [.025, .975], method='linear').tolist(),
                      bootstrap=dict(groups=len(groups), repeats=bootstrap, seed=seed,
                        unit='distributed512_parent_not_verified_original_scene', method='percentile'))
    return result
