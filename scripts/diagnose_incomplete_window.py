"""Read-only U-late comparison: zero 128 delta for incomplete query windows.

The normal 128 query is executed first for every candidate. Only candidates
with fewer than the locked 81 valid response samples are reverted to their
coarse coordinate and original geometric validity. No 256 query is executed.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from sdgm.continuation_diagnostics import state_digest
from sdgm.deferred_contracts import HypothesisBank
from sdgm.deferred_pipeline import prepare_matching, run_prepared, synchronize
from sdgm.incomplete_window_diagnostic import IncompleteWindowIntervention, cached_readout, response_probes
from sdgm.io import save_json, save_csv
from sdgm.raw_lineage import sha256_file
from sdgm.locator_stage_intervention import StageIntervention
from scripts.evaluate_shared_locator_nine import preflight, BANK_KEYS, POOL_KEYS, numpy, pack_route


@torch.no_grad()
def run(config_path, output, pilot=False):
    # This is an evaluation-only script; fail if any caller tries to construct an optimizer.
    torch.optim.Optimizer.__init__ = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError('No optimizer in incomplete-window diagnosis'))
    diagnostic = json.loads(Path(config_path).read_text())
    cfg = json.loads(Path(diagnostic['nine_config']).read_text())
    prior_root = Path(diagnostic['prior_stage_root'])
    for name, expected in diagnostic['prior_sha256'].items():
        if sha256_file(prior_root / name) != expected:
            raise ValueError('Prior stage archive identity changed: ' + name)
    prior_files = json.loads((prior_root / 'pair_state_files.json').read_text())
    prior_rows = {r['sample_id']: r for r in json.loads((prior_root / 'per_pair.json').read_text())
                  if r['intervention'] == 'only128'}
    out = Path(output)
    if out.exists():
        raise FileExistsError('Use a new output directory for every diagnostic run')
    out.mkdir(parents=True)
    (out / 'pair_states').mkdir()
    save_json(out / 'locked_protocol.json', dict(config=diagnostic, intervention='valid_query_count<81',
        stages=('normal128_then_zero256',), gt_inference=False, optimizer_updates=0))
    source_paths = [config_path, diagnostic['nine_config'], 'scripts/diagnose_incomplete_window.py',
        'sdgm/incomplete_window_diagnostic.py', 'sdgm/locator_stage_intervention.py',
        'sdgm/deferred_pipeline.py', 'sdgm/deferred_locator_adaptation.py',
        'sdgm/deferred_geometry.py', 'sdgm/multicandidate_geometry.py']
    source_hashes = {p: sha256_file(p) for p in source_paths}
    save_json(out / 'source_hashes.json', source_hashes)
    # Reuse the frozen nine-route preflight, which verifies split, weights, and plans.
    model, legacy, locators, view, pipeline, numerics, foundation, device = preflight(cfg, out)
    locator = locators['U']
    before = {n: state_digest(m.state_dict()) for n, m in
              dict(model=model, legacy=legacy, U=locator).items()}
    fixed_root = Path(cfg['output'])
    old_files = json.loads((fixed_root / 'pair_state_files.json').read_text())
    methods = json.loads((fixed_root / 'method_order.json').read_text())
    u_index = methods.index('U-late')
    rows = []
    states = []
    tick = time.perf_counter()
    loader = DataLoader(view, batch_size=1, shuffle=False)
    for pair, batch in enumerate(loader):
        if pilot and pair >= 2:
            break
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        prepared = prepare_matching(model, locator, batch['optical'], batch['sar'],
            batch['source_support'], batch['target_support'], batch['id'], locator.config)
        oldpath = fixed_root / old_files[pair]['path']
        if sha256_file(oldpath) != old_files[pair]['sha256']:
            raise ValueError('Archived candidate state changed')
        with np.load(oldpath, allow_pickle=False) as z:
            old = {k: z[k] for k in z.files}
        prior_path = prior_root / prior_files[pair]['path']
        if sha256_file(prior_path) != prior_files[pair]['sha256']:
            raise ValueError('Prior diagnostic candidate state changed')
        with np.load(prior_path, allow_pickle=False) as z:
            prior = {k: z[k] for k in z.files}
        if str(prior['sample_id']) != batch['id'][0] or str(old['sample_id']) != batch['id'][0]:
            raise ValueError('Sample order mismatch')
        for key in BANK_KEYS:
            np.testing.assert_array_equal(numpy(getattr(prepared.bank, key)[0]), old[key])
        pool = HypothesisBank(torch.tensor(old['hypothesis_affine_coarse'][None], device=device),
            torch.tensor(old['hypothesis_valid'][None], device=device),
            torch.tensor(old['hypothesis_id'][None], device=device),
            (dict(exact_fixed_archived_nine_pool=True),)).validate(1)
        results = {}
        for name, wrapper in [('only128', StageIntervention(locator, 'only128')),
                              ('incomplete128_zero', IncompleteWindowIntervention(locator))]:
            synchronize(device)
            started = time.perf_counter()
            result = run_prepared(prepared, wrapper, 'multi_late_shared', locator.config,
                numerics, foundation['geometry'], pool=pool)
            synchronize(device)
            timing = dict(complete_seconds=time.perf_counter() - started, **result['timings'])
            arrays, row, gt, gtvalid = pack_route(prepared, result, batch, cfg, timing)
            row.update(pair_index=pair, intervention=name, sample_id=batch['id'][0],
                family_id=batch['family_id'][0], timed_scope='post shared preparation')
            results[name] = (result, arrays, row)
            rows.append(row)
        normal, normal_arrays, normal_row = results['only128']
        fallback, fallback_arrays, fallback_row = results['incomplete128_zero']
        if fallback['hypothesis_bank'] is not pool:
            raise RuntimeError('Fallback hypothesis object changed')
        # The normal and fallback paths share the exact initial candidate/pool.
        if normal['candidate_bank'] is not fallback['candidate_bank'] or normal['hypothesis_bank'] is not pool:
            raise RuntimeError('Candidate/hypothesis identity was not shared')
        # Cached normal 128 result must equal the archived U-late 128 state.
        np.testing.assert_array_equal(normal_arrays['xy128'], old['xy128'][u_index])
        np.testing.assert_array_equal(normal_arrays['valid128'], old['valid128'][u_index])
        # Fallback changes only incomplete slots, and has no 256 sampling.
        prior_normal = wrapper.normal128
        for key in ['clean_cost', 'probability', 'sample_valid', 'query_centers', 'predicted_xy_unmasked']:
            torch.testing.assert_close(normal['stage128']['diagnostics'][key], prior_normal['diagnostics'][key], atol=0, rtol=0)
        d = normal['stage128']['diagnostics']
        count = numpy(d['sample_valid'][0].sum(-1))
        np.testing.assert_array_equal(count, prior['response128_valid_sample_count'])
        for key in ['clean_cost','probability','sample_valid']:
            archive_key = 'example_response128_' + key
            if archive_key in prior:
                np.testing.assert_array_equal(numpy(d[key][0]), prior[archive_key])
        incomplete = count < 81
        np.testing.assert_array_equal(fallback_arrays['xy128'][incomplete], old['candidate_xy_coarse'][incomplete])
        np.testing.assert_array_equal(fallback_arrays['valid128'][incomplete], (old['candidate_valid'] & old['source_valid'][:, None])[incomplete])
        np.testing.assert_array_equal(fallback_arrays['xy128'][~incomplete], normal_arrays['xy128'][~incomplete])
        np.testing.assert_array_equal(fallback_arrays['valid128'][~incomplete], normal_arrays['valid128'][~incomplete])
        if fallback['refinement_candidates256'] != 0:
            raise RuntimeError('Fallback unexpectedly executed 256 queries')
        for key in normal_arrays:
            np.testing.assert_array_equal(normal_arrays[key], prior['intervention_' + key][1])
        historic = prior_rows[batch['id'][0]]
        for key in ['success_le3px','rmse_px','final_valid','failure_stage','fit_eligible_count','robust_inlier_count']:
            if normal_row[key] != historic[key]:
                raise RuntimeError('Normal only128 backend changed: ' + key)
        # Preserve raw normal query diagnostics and intervention-specific coordinates.
        old2 = prior
        score = numpy(d['clean_cost'][0]); support = numpy(d['sample_valid'][0])
        offset = numpy(d['offset_xy_original_px']); temperature = d['temperature']
        probes = response_probes(score, support, offset, temperature)
        actual = numpy(d['predicted_xy_unmasked'][0] - d['query_centers'][0])
        active_support = support.any(-1)
        max_readout_error = float(np.abs(probes['actual_readout_delta'][active_support] - actual[active_support]).max())
        if max_readout_error > 5e-5:
            raise RuntimeError('Independent cached readout disagrees with actual soft-offset')
        np.savez_compressed(out / 'pair_states' / f'{pair:04d}.npz',
            source_xy=old2['source_xy'], source_valid=old2['source_valid'],
            candidate_xy_coarse=old2['candidate_xy_coarse'], candidate_valid=old2['candidate_valid'],
            candidate_id=old2['candidate_id'], gt_xy=old2['gt_xy'], gt_valid=old2['gt_valid'],
            fallback_xy128=fallback_arrays['xy128'], fallback_valid128=fallback_arrays['valid128'],
            incomplete128=incomplete, normal_delta128=old2['normal_delta128'],
            fallback_delta128=fallback_arrays['xy128'] - old2['candidate_xy_coarse'],
            normal_error128=np.linalg.norm(normal_arrays['xy128'] - old2['gt_xy'][:, None], axis=-1),
            fallback_error128=np.linalg.norm(fallback_arrays['xy128'] - old2['gt_xy'][:, None], axis=-1),
            response128_valid_sample_count=old2['response128_valid_sample_count'],
            response128_gt_reachable=old2['response128_gt_reachable'],
            normal_actual_delta128=actual, normal_predicted_xy=numpy(d['predicted_xy_unmasked'][0]),
            normal_score128=score, normal_probability128=numpy(d['probability'][0]),
            normal_sample_valid128=support, offset_xy=offset, temperature=np.array(temperature),
            readout_check_max_error=np.array(max_readout_error),
            fallback_applied_delta128=numpy(fallback['stage128']['delta_xy'][0]),
            source_geometry_json=np.array(json.dumps(d['source_geometry'],sort_keys=True)),
            target_geometry_json=np.array(json.dumps(d['target_geometry'],sort_keys=True)),
            **{'probe_' + k: v for k, v in probes.items()},
            **{'normal_' + k: v for k,v in normal_arrays.items()},
            **{'fallback_' + k: v for k,v in fallback_arrays.items() if k not in ['xy128','valid128']})
        states.append(dict(path=f'pair_states/{pair:04d}.npz', pair_index=pair,
            sample_id=batch['id'][0], sha256=sha256_file(out / 'pair_states' / f'{pair:04d}.npz')))
        if (pair + 1) % 25 == 0 or pilot:
            print(json.dumps(dict(pairs=pair + 1, total=len(view))), flush=True)
    after = {n: state_digest(m.state_dict()) for n, m in
             dict(model=model, legacy=legacy, U=locator).items()}
    if before != after or source_hashes != {p: sha256_file(p) for p in source_paths}:
        raise RuntimeError('Frozen state or source changed')
    save_json(out / 'pair_state_files.json', states)
    save_json(out / 'per_pair.json', rows)
    save_json(out / 'frozen_before_after.json', dict(before=before, after=after))
    save_json(out / 'completion.json', dict(completed=True, phase='pilot' if pilot else 'full952', pairs=len(states), optimizer_created=False,
        optimizer_updates=0, training=False, no_256_query_for_fallback=True,
        original_candidate_and_pool_unchanged=True, normal_128_matches_archived=True,
        elapsed_seconds=time.perf_counter() - tick, OS_final_test=False, UBCv2=False,
        normal_only128_backend_matches_prior=True, full_query_support_response_unchanged=True,
        numeric_readout_tolerance_px=5e-5, not_deployable_performance_claim=True))



if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/incomplete128_diagnostic.json')
    p.add_argument('--output', required=True)
    p.add_argument('--pilot', action='store_true')
    a = p.parse_args()
    run(a.config, a.output, a.pilot)
