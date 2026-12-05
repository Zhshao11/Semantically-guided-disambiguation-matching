"""Deterministic unit checks; optional --baseline-root checks 10176 cached cases."""
import argparse
import json
import os
from pathlib import Path
import types
import numpy as np
import registration_metrics as m


def synthetic_checks():
    rows = [dict(pair_id='A', NCM=8, initial_correct_unique=10, NOM=20),
            dict(pair_id='B', NCM=1, initial_correct_unique=2, NOM=4)]
    r = m.summarize_metrics(rows, ['A', 'B'])
    assert r['NCM_mean'] == 4.5
    assert np.isclose(r['Recall_macro_percent'], 65)
    assert np.isclose(r['Precision_macro_percent'], 32.5)
    assert r['Recall_micro_percent'] == 75 and r['Precision_micro_percent'] == 37.5
    p = np.array([[10., 10], [10.5, 10], [50, 50], [70, 70]])
    q = np.array([[10., 10], [10, 10], [53, 50], [72.999, 70]])
    r = m.pair_metrics('edge', p, q, [0, 1, 2], np.eye(2, 3))
    assert (r['NCM'], r['initial_correct_unique'], r['NOM']) == (1, 2, 3)
    assert m.correct_target_unique([[10, 10], [10, 10]], [[10, 10], [10.00001, 10]], np.eye(2, 3)) == 2
    assert m.pair_metrics('empty', [], [], [], np.eye(2, 3))['Recall'] == 0
    p, q = m.fixed_probes(np.eye(2, 3))
    assert len(p) == 256 and np.array_equal(p[0], [7.5, 7.5])
    assert m.registration_error(np.eye(2, 3), p, q)['rmse_px'] == 0
    estimate = np.array([[1., 0, 3], [0, 1, 4]])
    e = m.registration_error(estimate, p, q)
    assert e['rmse_px'] == 5 and not e['success_at_5']
    assert m.registration_error(None, p, q)['rmse_px'] is None
    base = dict(NCM=0, initial_correct_unique=0, NOM=0)
    rows = [dict(base, pair_id='a', solved=True, rmse_px=2),
            dict(base, pair_id='b', solved=False, rmse_px=None)]
    r = m.summarize_accuracy(rows, ['a', 'b'])
    assert r['SR_percent'] == 50 and r['RMSE_pixel'] == 2
    h = np.array([[1., 0, 17], [0, 1, -6]])
    masks = m.reference_support(h)
    pa, qa = m.fixed_probes(h, mask0=masks[0], mask1=masks[1])
    m.registration_error(estimate, pa, qa)
    pb, qb = m.fixed_probes(h, mask0=masks[0], mask1=masks[1])
    assert np.array_equal(pa, pb) and np.array_equal(qa, qb)
    g = np.array([[x, y] for y in [20., 80., 160.] for x in [20., 70., 120., 200.]])
    t = g + [2, 3]; t[-1] += 100
    idx, estimate, status = m.common_affine_output(g, t)
    assert len(idx) == 11 and status == 'estimated'
    assert len(m.common_affine_output(g[:3], t[:3])[0]) == 0
    p, q, c, indices = m.filter_initial_matches([[1, 1], [np.nan, 1], [-1, 1]], [[1, 1]] * 3)
    assert indices.tolist() == [0]
    try:
        m.filter_initial_matches([1, 2, 3, 4], [[1, 2], [3, 4]])
        raise AssertionError('Malformed coordinate shape accepted')
    except ValueError:
        pass
    return True


def resource_checks(device='cpu', physical_gpu=None):
    import torch
    from adapter_example import build
    torch.set_num_threads(4)
    bundle = build({}, device)
    model = bundle['model']
    p = m.count_parameters(model)
    assert p['Params'] == 18 and p['Params_M'] == 18 / 1e6
    samples = bundle['samples'][:2]
    f = m.measure_flops(model, samples, bundle['prepare_inputs'], bundle['forward_fn'], device=device)
    assert all(r['total_FLOPs'] == 4718592 for r in f['records']), f
    from torch.utils.flop_counter import FlopCounterMode
    with m.evaluation_mode(model):
        inputs = bundle['prepare_inputs'](samples[0], device)
        with FlopCounterMode(display=False) as counter:
            bundle['forward_fn'](model, inputs)
    assert counter.get_total_flops() == f['records'][0]['registered_FLOPs']
    opaque = types.SimpleNamespace(kernel=lambda x: x)
    original = opaque.kernel
    def forward_with_opaque(model, inputs):
        opaque.kernel(inputs['image0'])
        return bundle['forward_fn'](model, inputs)
    extra = m.measure_flops(model, samples, bundle['prepare_inputs'], forward_with_opaque,
        device=device, opaque_specs=[(opaque, 'kernel', lambda x: 123)])
    assert extra['records'][0]['total_FLOPs'] == 4718592 + 123
    assert opaque.kernel is original
    s = m.benchmark_speed(model, samples, bundle['prepare_inputs'], bundle['forward_fn'],
        device=device, physical_gpu=physical_gpu, rounds=1, warmup=1, repeats=2)
    assert s['measurements'] == 4
    assert np.isclose(s['Speed_FPS'], 4 / s['timed_serial_loop_seconds'])
    return dict(passed=True, device=device, physical_gpu=physical_gpu,
        toy_parameters=p['Params'], toy_forward_FLOPs=f['records'][0]['total_FLOPs'],
        opaque_addition_and_restore=True, standard_counter_equal=True,
        serial_FPS_smoke=s['Speed_FPS'])


def baseline_checks(root):
    root = Path(root)
    plan = json.loads((root / 'registration_benchmark_os8044_v1/data/os8044_v1/plan.json').read_text())['test']
    references = {r['pair_id']: r['A_forward'] for r in plan}
    paths = dict(eloftr='registration_benchmark_os8044_v1',
        aspanformer='registration_benchmark_aspan_os8044_v1',
        topicfm='registration_benchmark_topicfm_os8044_v1',
        casmtr='registration_benchmark_casmtr_os8044_v1',
        geoformer='registration_benchmark_geoformer_os8044_v1',
        xoftr='registration_benchmark_xoftr_os8044_v1')
    results = {}
    for method, folder in paths.items():
        with np.load(root / 'registration_benchmark_complete_metrics_20261205_v1' / method / 'correspondences.npz') as z:
            source, target, offsets = z['source'], z['target'], z['offsets']
            scores, ids = z['confidence'], z['pair_ids'].tolist()
        gold = [json.loads(v) for v in (root / 'registration_benchmark_FHReg_stats_20261205_v1/results' / method / 'per_pair.jsonl').read_text().splitlines()]
        final = 'final_unfused' if method == 'eloftr' else 'final'
        original = [json.loads(v) for v in (root / folder / 'runs' / (method + '_os8044_v1') / final / 'test_records.jsonl').read_text().splitlines()]
        byid = {r['pair_id']: r for r in original}
        rows = []
        max_diff = 0.
        for i, pair_id in enumerate(ids):
            lo, hi = offsets[i:i + 2]
            masks = m.reference_support(references[pair_id])
            row = m.evaluate_pair(pair_id, source[lo:hi], target[lo:hi], scores[lo:hi],
                references[pair_id], mask0=masks[0], mask1=masks[1])
            old, orig = gold[i], byid[pair_id]
            assert row['pair_id'] == old['pair_id']
            for key in ['initial_matches', 'initial_correct_unique', 'NOM', 'NCM', 'Recall', 'Precision', 'filter_status']:
                assert row[key] == old[key], (method, i, key, row[key], old[key])
            assert row['solved'] == orig['solved'], (method, i, 'solved')
            if row['solved']:
                diff = abs(row['rmse_px'] - orig['rmse_px'])
                max_diff = max(max_diff, diff)
                assert diff < 1e-9, (method, i, 'rmse', row['rmse_px'], orig['rmse_px'])
            rows.append(row)
        result = m.summarize_accuracy(rows, ids)
        results[method] = dict(pairs=len(rows), max_RMSE_abs_difference=max_diff,
            SR_percent=result['SR_percent'], NCM=result['NCM'],
            Recall_percent=result['Recall_percent'], Precision_percent=result['Precision_percent'],
            RMSE_pixel=result['RMSE_pixel'])
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-root')
    p.add_argument('--gpu')
    p.add_argument('--resources', action='store_true')
    args = p.parse_args()
    if args.gpu:
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    result = dict(synthetic_checks=synthetic_checks())
    if args.resources:
        result['resources'] = resource_checks('cuda:0' if args.gpu else 'cpu', args.gpu)
    if args.baseline_root:
        result['baseline_10176_pairs'] = baseline_checks(args.baseline_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
