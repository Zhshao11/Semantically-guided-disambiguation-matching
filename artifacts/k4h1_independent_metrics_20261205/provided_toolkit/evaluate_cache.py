"""Offline first-five metrics; no model/project imports and no PyTorch needed."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from registration_metrics import evaluate_pair, reference_support, summarize_accuracy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, help='lossless NPZ correspondences')
    parser.add_argument('--plan', required=True, help='frozen plan.json')
    parser.add_argument('--split', default='test')
    parser.add_argument('--output', required=True)
    parser.add_argument('--expected-pairs', type=int, default=1696)
    parser.add_argument('--masks', help='optional NPZ: pair_ids, mask0[M,H,W], mask1[M,H,W]')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    plan_bytes = Path(args.plan).read_bytes()
    samples = json.loads(plan_bytes)[args.split]
    ids = [str(r['pair_id']) for r in samples]
    if len(ids) != args.expected_pairs or len(set(ids)) != len(ids):
        raise ValueError('Wrong planned count or duplicate pair IDs')
    with np.load(args.cache, allow_pickle=False) as z:
        cached_ids = list(map(str, z['pair_ids'].tolist()))
        source, target, offsets = z['source'], z['target'], z['offsets']
        confidence = z['confidence'] if 'confidence' in z.files else None
    if cached_ids != ids:
        raise ValueError('Cache must cover the full planned split exactly, in order')
    if (source.ndim != 2 or source.shape[1] != 2 or target.shape != source.shape
        or offsets.shape != (len(ids) + 1,)
        or not np.issubdtype(offsets.dtype, np.integer)
        or offsets[0] != 0 or offsets[-1] != len(source)
        or (np.diff(offsets) < 0).any()
        or (confidence is not None and confidence.shape != (len(source),))):
        raise ValueError('Malformed packed correspondence cache')
    masks = None
    if args.masks:
        with np.load(args.masks, allow_pickle=False) as z:
            if list(map(str, z['pair_ids'].tolist())) != ids:
                raise ValueError('Mask IDs do not match the plan')
            masks = z['mask0'], z['mask1']
        if any(m.shape != (len(ids), 256, 256) for m in masks):
            raise ValueError('Expected two Mx256x256 mask arrays')
    rows = []
    for i, sample in enumerate(samples):
        lo, hi = offsets[i:i + 2]
        reference = sample['A_forward']
        mask0, mask1 = ((masks[0][i], masks[1][i]) if masks is not None
                        else reference_support(reference))
        rows.append(evaluate_pair(ids[i], source[lo:hi], target[lo:hi],
            confidence[lo:hi] if confidence is not None else None,
            reference, mask0=mask0, mask1=mask1))
    summary = summarize_accuracy(rows, ids)
    summary.update(plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),
        cache_sha256=hashlib.sha256(Path(args.cache).read_bytes()).hexdigest(),
        split=args.split, numpy_version=np.__version__, opencv_version=cv2.__version__,
        masks='explicit' if masks is not None else 'OS affine reference support')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'per_pair.jsonl').write_text(''.join(
        json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows), encoding='utf-8')
    (output / 'accuracy.json').write_text(json.dumps(
        summary, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
