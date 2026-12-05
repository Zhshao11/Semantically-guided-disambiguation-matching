"""Portable eight-metric evaluation for the frozen OSdataset affine protocol.
NumPy/OpenCV suffice for accuracy; PyTorch is lazily imported for resources.
"""
import cv2
import numpy as np


def points_xy(value):
    value = np.asarray(value, dtype=np.float64)
    if value.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 2 or not np.isfinite(value).all():
        raise ValueError('Expected finite Nx2 points in continuous (x,y) pixels')
    return value


def affine_matrix(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape == (2, 3):
        value = np.vstack([value, [0., 0., 1.]])
    if (value.shape != (3, 3) or not np.isfinite(value).all()
            or not np.allclose(value[2], [0., 0., 1.], rtol=0, atol=1e-12)
            or np.linalg.matrix_rank(value[:2, :2]) < 2):
        raise ValueError('Expected a finite nonsingular affine reference')
    return value


def correct_target_unique(source, target, reference, threshold_px=3.):
    source, target = points_xy(source), points_xy(target)
    if source.shape != target.shape:
        raise ValueError('Source/target shapes differ')
    reference = affine_matrix(reference)
    if threshold_px != 3.:
        raise ValueError('This comparison fixes strict3px matching correctness')
    projected = source @ reference[:2, :2].T + reference[:2, 2]
    correct = np.linalg.norm(projected - target, axis=1) < threshold_px
    # Correctness FIRST, then exact target-coordinate deduplication.
    return int(len(np.unique(target[correct], axis=0)))


def common_affine_output(source, target):
    """Return indices into I, accepted estimated matrix, and backend status.
    The inputs I have already passed native score and common validity filters.
    No reference/GT argument is accepted here.
    """
    source, target = points_xy(source), points_xy(target)
    if source.shape != target.shape:
        raise ValueError('Source/target shapes differ')
    empty = np.empty(0, dtype=np.int64)
    if len(source) == 0:
        return empty, None, 'empty_matches'
    if len(source) < 3:
        return empty, None, 'insufficient_matches'
    if np.linalg.matrix_rank(source - source.mean(0)) < 2:
        return empty, None, 'degenerate_matches'
    cv2.setRNGSeed(20261125)  # reset separately for every image pair
    estimated, mask = cv2.estimateAffine2D(
        source.astype(np.float32), target.astype(np.float32),
        method=cv2.RANSAC, ransacReprojThreshold=3.,
        maxIters=5000, confidence=.999, refineIters=10)
    if estimated is None or mask is None:
        return empty, None, 'ransac_failed_or_insufficient_inliers'
    try:
        affine_matrix(estimated)
    except ValueError:
        return empty, None, 'ransac_failed_or_insufficient_inliers'
    indices = np.flatnonzero(mask.ravel().astype(bool))
    if len(indices) < 6:
        return empty, None, 'ransac_failed_or_insufficient_inliers'
    return indices, estimated, 'estimated'


def pair_metrics(pair_id, source, target, output_indices, reference):
    """Return B_i,NOM_i,NCM_i and ratios in [0,1]; never round coordinates."""
    source, target = points_xy(source), points_xy(target)
    if source.shape != target.shape:
        raise ValueError('Source/target shapes differ')
    values = np.asarray(output_indices)
    if values.ndim != 1 or (values.size and not np.issubdtype(values.dtype, np.integer)):
        raise ValueError('output_indices must be a 1D integer subset of I')
    indices = values.astype(np.int64)
    if (len(indices) != len(np.unique(indices))
            or (len(indices) and ((indices < 0).any() or (indices >= len(source)).any()))):
        raise ValueError('Duplicate or out-of-range output indices')
    b = correct_target_unique(source, target, reference)
    ncm = correct_target_unique(source[indices], target[indices], reference)
    nom = len(indices)
    if not (0 <= ncm <= b and ncm <= nom):
        raise ValueError('O must be an unchanged subset of I')
    return dict(pair_id=str(pair_id), initial_matches=len(source),
                initial_correct_unique=b, NOM=nom, NCM=ncm,
                Recall=ncm / b if b else 0.,
                Precision=ncm / nom if nom else 0.)


def summarize_metrics(rows, expected_pair_ids):
    """Macro main metrics; all planned pairs, including empty/failure rows."""
    expected = [str(p) for p in expected_pair_ids]
    actual = [str(r['pair_id']) for r in rows]
    if not expected or len(set(expected)) != len(expected) or actual != expected:
        raise ValueError('Rows must contain each planned pair exactly once, in order')
    recalls, precisions = [], []
    for r in rows:
        if not (0 <= r['NCM'] <= r['initial_correct_unique'] and r['NCM'] <= r['NOM']):
            raise ValueError('Invalid correspondence counts')
        recall = r['NCM'] / r['initial_correct_unique'] if r['initial_correct_unique'] else 0.
        precision = r['NCM'] / r['NOM'] if r['NOM'] else 0.
        recalls.append(recall)
        precisions.append(precision)
    total_ncm = sum(r['NCM'] for r in rows)
    total_b = sum(r['initial_correct_unique'] for r in rows)
    total_nom = sum(r['NOM'] for r in rows)
    return dict(
        pairs=len(rows), NCM_mean=total_ncm / len(rows),
        Recall_macro_percent=100 * float(np.mean(recalls)),
        Precision_macro_percent=100 * float(np.mean(precisions)),
        Recall_micro_percent=100 * total_ncm / total_b if total_b else 0.,
        Precision_micro_percent=100 * total_ncm / total_nom if total_nom else 0.,
        initial_correct_unique_total=total_b, NOM_total=total_nom,
        NCM_total=total_ncm,
        zero_initial_correct_pairs=sum(r['initial_correct_unique'] == 0 for r in rows),
        empty_output_pairs=sum(r['NOM'] == 0 for r in rows))


# ---------- Prediction validity, independent registration error and SR ----------
from dataclasses import dataclass
from contextlib import contextmanager
import functools
import os
import subprocess
import time


def mask_at(points, mask):
    points = points_xy(points)
    if mask is None:
        return np.ones(len(points), dtype=bool)
    mask = np.asarray(mask, dtype=np.float32)
    if mask.ndim != 2:
        raise ValueError('A validity mask must be HxW')
    result = []
    for start in range(0, len(points), 16384):
        p = points[start:start + 16384].astype(np.float32)
        value = cv2.remap(mask, p[:, 0, None], p[:, 1, None],
                          interpolation=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        result.append(value[:, 0] > .999)
    return np.concatenate(result) if result else np.empty(0, dtype=bool)


def inside_image(points, width=256, height=256):
    points = points_xy(points)
    return ((points >= 0) & (points <= [width - 1, height - 1])).all(axis=1)


def filter_initial_matches(source, target, scores=None, *, mask0=None,
                           mask1=None, width=256, height=256):
    """Public pre-RANSAC finite/score/bounds/support filter; never deduplicate.
    Returns I_source,I_target,I_scores,indices_into_raw_prediction.
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.size == 0: source = np.empty((0, 2), dtype=np.float64)
    if target.size == 0: target = np.empty((0, 2), dtype=np.float64)
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != 2 or target.shape[1] != 2:
        raise ValueError('Prediction points must have shape Nx2')
    scores = (np.ones(len(source)) if scores is None
              else np.asarray(scores, dtype=np.float64))
    if source.shape != target.shape or scores.shape != (len(source),):
        raise ValueError('Prediction coordinate/score shapes differ')
    keep = (np.isfinite(source).all(1) & np.isfinite(target).all(1)
            & np.isfinite(scores) & (scores >= 0))
    # Bounds may be checked directly on arrays that still contain nonfinite rows.
    keep &= ((source >= 0) & (source <= [width - 1, height - 1])).all(1)
    keep &= ((target >= 0) & (target <= [width - 1, height - 1])).all(1)
    indices = np.flatnonzero(keep)
    valid = mask_at(source[indices], mask0) & mask_at(target[indices], mask1)
    indices = indices[valid]
    return source[indices], target[indices], scores[indices], indices


def reference_support(reference, width=256, height=256, min_weight=.999):
    """OSdataset-only support rule: initially valid SAR, forward affine warp.
    Supply real masks yourself if the data have additional NoData/occlusion.
    """
    reference = affine_matrix(reference)
    if not 0 <= min_weight < 1:
        raise ValueError('Support threshold must lie in [0,1)')
    weights = cv2.warpAffine(np.ones((height, width), np.float32),
                             reference[:2], (width, height),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.ones((height, width), dtype=bool), weights > min_weight


def fixed_probes(reference, *, mask0=None, mask1=None, width=256,
                 height=256, grid=(16, 16)):
    """Cell centers in the original pixel frame; never model-selected points."""
    reference = affine_matrix(reference)
    gh, gw = grid
    if gh < 1 or gw < 1:
        raise ValueError('Grid dimensions must be positive')
    y, x = np.meshgrid((np.arange(gh) + .5) * height / gh - .5,
                        (np.arange(gw) + .5) * width / gw - .5, indexing='ij')
    p = np.stack([x.ravel(), y.ravel()], axis=1)
    q = p @ reference[:2, :2].T + reference[:2, 2]
    keep = (inside_image(q, width, height) & mask_at(p, mask0)
            & mask_at(q, mask1))
    if not keep.any():
        raise ValueError('Invalid reference: no fixed valid evaluation probes')
    return p[keep], q[keep]


def registration_error(estimated, source_probes, target_probes):
    p, q = points_xy(source_probes), points_xy(target_probes)
    if p.shape != q.shape or not len(p):
        raise ValueError('Reference probes must be paired and nonempty')
    failure = dict(solved=False, rmse_px=None, success_at_5=False,
                   evaluation_points=len(p))
    if estimated is None:
        return failure
    try:
        estimated = affine_matrix(estimated)
    except ValueError:
        return failure
    predicted = p @ estimated[:2, :2].T + estimated[:2, 2]
    rmse = float(np.sqrt(np.mean(np.sum((predicted - q) ** 2, axis=1))))
    if not np.isfinite(rmse):
        return failure
    return dict(solved=True, rmse_px=rmse, success_at_5=bool(rmse < 5.),
                evaluation_points=len(p))


def evaluate_pair(pair_id, source, target, scores, reference, *, mask0=None,
                  mask1=None, width=256, height=256):
    """First five metrics; GT is not passed to prediction or affine fitting."""
    p, q, _, raw_ids = filter_initial_matches(
        source, target, scores, mask0=mask0, mask1=mask1,
        width=width, height=height)
    output, estimated, status = common_affine_output(p, q)
    row = pair_metrics(pair_id, p, q, output, reference)
    probes, truth = fixed_probes(reference, mask0=mask0, mask1=mask1,
                                 width=width, height=height)
    row.update(registration_error(estimated, probes, truth))
    row.update(filter_status=status, estimated_matrix=(estimated.tolist()
               if estimated is not None else None),
               initial_indices_into_raw=raw_ids.tolist(),
               output_indices_into_initial=output.tolist())
    return row


def summarize_accuracy(rows, expected_pair_ids):
    matching = summarize_metrics(rows, expected_pair_ids)
    finite_errors = []
    for r in rows:
        e = r['rmse_px']
        if e is not None and (not np.isfinite(e) or e < 0):
            raise ValueError('Failed error is None, never NaN/inf/negative')
        if bool(r['solved']) != (e is not None):
            raise ValueError('Inconsistent solved/RMSE record')
        if e is not None:
            finite_errors.append(float(e))
    errors = np.asarray(finite_errors, dtype=np.float64)
    sr = 100 * sum(r['rmse_px'] is not None and r['rmse_px'] < 5.
                   for r in rows) / len(rows)
    return dict(
        SR_percent=sr, NCM=matching['NCM_mean'],
        Recall_percent=matching['Recall_macro_percent'],
        Precision_percent=matching['Precision_macro_percent'],
        RMSE_pixel=float(errors.mean()) if len(errors) else None,
        RMSE_median_pixel=float(np.median(errors)) if len(errors) else None,
        RMSE_P90_pixel=float(np.quantile(errors, .9)) if len(errors) else None,
        valid_estimates=len(errors), failed_estimates=len(rows) - len(errors),
        matching_details=matching)


# ---------- Params, forward arithmetic FLOPs and measured serial Speed ----------
@dataclass(frozen=True)
class InferencePair:
    """No reference transform/probes: this is the prediction-only input API."""
    pair_id: str
    image0: np.ndarray
    image1: np.ndarray
    mask0: object = None
    mask1: object = None


def prepare_grayscale(pair, device):
    """Default uint8 grayscale preprocessing. Replace for native RGB/log/etc."""
    import torch
    tensors = {}
    for name, value in [('image0', pair.image0), ('image1', pair.image1)]:
        value = np.asarray(value)
        if value.ndim != 2 or value.dtype != np.uint8:
            raise ValueError('Default preprocessing expects HxW uint8 grayscale')
        tensors[name] = (torch.from_numpy(value.copy())[None, None].float()
                         .div_(255).to(device))
    for name, value in [('mask0', pair.mask0), ('mask1', pair.mask1)]:
        if value is not None:
            tensors[name] = torch.from_numpy(np.asarray(value).copy()).to(device)
    return tensors


def count_parameters(model):
    count = sum(p.numel() for p in model.parameters())
    return dict(Params=int(count), Params_M=count / 1e6,
                trainable_parameters=sum(p.numel() for p in model.parameters()
                                          if p.requires_grad))


@contextmanager
def evaluation_mode(model):
    import torch
    modes = {module: module.training for module in model.modules()}
    model.eval()
    try:
        with torch.inference_mode():
            yield
    finally:
        for module, mode in modes.items():
            module.training = mode


class GlobalOnlyTracker:
    # Inference-only global totals. Avoid backward hooks on scalar parameters
    # passed as module inputs under inference_mode (PyTorch ModuleTracker issue).
    parents = {'Global'}
    def __enter__(self): return self
    def __exit__(self, *args): return False


class OpaqueFlops:
    """specs=[(module, attribute_name, flop_function), ...].
    flop_function(*args, **kwargs) returns extra opaque FORWARD FLOPs.
    Only register truly opaque ops; don't double count traced torch matmuls.
    """
    def __init__(self, specs=()):
        self.specs = list(specs)
        keys = [(id(module), name) for module, name, _ in self.specs]
        if len(keys) != len(set(keys)):
            raise ValueError('An opaque op must be registered only once')
        self.total = 0
        self.breakdown = {}
        self.originals = []

    def reset(self):
        self.total = 0
        self.breakdown = {}

    def __enter__(self):
        # Validate every binding before modifying any of them.
        for module, name, _ in self.specs:
            if not callable(getattr(module, name)):
                raise ValueError('Opaque binding must be callable')
        for module, name, formula in self.specs:
            original = getattr(module, name)
            key = getattr(module, '__name__', type(module).__name__) + '.' + name
            def make_wrapper(fn, formula, key):
                @functools.wraps(fn)
                def wrapper(*args, **kwargs):
                    result = fn(*args, **kwargs)
                    value = int(formula(*args, **kwargs))
                    if value < 0:
                        raise ValueError('Negative FLOPs')
                    self.total += value
                    self.breakdown[key] = self.breakdown.get(key, 0) + value
                    return result
                return wrapper
            setattr(module, name, make_wrapper(original, formula, key))
            self.originals.append((module, name, original))
        return self

    def __exit__(self, *args):
        for module, name, original in reversed(self.originals):
            setattr(module, name, original)
        self.originals.clear()
        return False


def measure_flops(model, samples, prepare_inputs, forward_fn, *, device='cpu',
                  opaque_specs=(), opaque_ops_present=False):
    """Native forward conv/GEMM/attention arithmetic; 1MAC=2FLOPs.
    prepare_inputs(pair,device) is outside counting; forward_fn(model,inputs)
    must execute the full actual native forward. Not a count of all system ops.
    """
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    if not samples:
        raise ValueError('FLOPs require fixed representative real inputs')
    if any(s.image0.shape[:2] != (256, 256) or s.image1.shape[:2] != (256, 256)
           for s in samples):
        raise ValueError('This protocol requires two 256x256 images per pair')
    if opaque_ops_present and not opaque_specs:
        raise ValueError('Supply FLOPs formulas for opaque CUDA/custom ops')
    records = []
    with evaluation_mode(model), OpaqueFlops(opaque_specs) as extra:
        for sample in samples:
            inputs = prepare_inputs(sample, device)
            extra.reset()
            counter = FlopCounterMode(display=False)
            counter.mod_tracker = GlobalOnlyTracker()
            with counter:
                result = forward_fn(model, inputs)
            registered = int(counter.get_total_flops())
            records.append(dict(pair_id=str(sample.pair_id),
                registered_FLOPs=registered, opaque_FLOPs=extra.total,
                total_FLOPs=registered + extra.total,
                opaque_breakdown=dict(extra.breakdown),
                registered_breakdown={str(k): int(v) for k, v in
                                       counter.flop_counts['Global'].items()}))
            del result, inputs
    values = np.asarray([r['total_FLOPs'] for r in records], dtype=float) / 1e9
    return dict(GFLOPs=float(values.mean()), GFLOPs_median=float(np.median(values)),
                GFLOPs_min=float(values.min()), GFLOPs_max=float(values.max()),
                pairs=len(records), MAC_convention='1MAC=2FLOPs',
                scope='forward conv/GEMM/attention plus declared opaque ops; '
                      'excludes elementwise,normalization,interpolation,indexing,'
                      'transfers and OpenCV geometry', records=records,
                torch_version=torch.__version__)


def gpu_exclusive(physical_gpu):
    lines = subprocess.check_output([
        'nvidia-smi', '-i', str(physical_gpu),
        '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    others = [int(v.strip()) for v in lines.splitlines()
               if v.strip().isdigit() and int(v.strip()) != os.getpid()]
    if others:
        raise RuntimeError('GPU not exclusive; discard this measurement: '
                           + str(others))


def gpu_metadata(physical_gpu):
    return subprocess.check_output([
        'nvidia-smi', '-i', str(physical_gpu),
        '--query-gpu=index,uuid,name,driver_version,memory.total',
        '--format=csv,noheader'], text=True).strip()


def _prediction_numpy(result):
    if not isinstance(result, (tuple, list)) or len(result) != 3:
        raise ValueError('forward_fn must return source,target,confidence')
    arrays = []
    for value in result:
        if hasattr(value, 'detach'):
            value = value.detach().float().cpu().numpy()
        arrays.append(np.asarray(value))
    return tuple(arrays)


def benchmark_speed(model, samples, prepare_inputs, forward_fn, *, device='cpu',
                    physical_gpu=None, rounds=3, warmup=3, repeats=5,
                    require_exclusive=True):
    """CPU uint8 pair -> native forward -> D2H -> common affine/failure.
    No loading, disk I/O, synthetic generation or GT evaluation inside timers.
    Use a fresh process without training optimizers; samples already in RAM.
    """
    import torch
    device = torch.device(device)
    if not samples or rounds < 1 or repeats < 1 or warmup < 0:
        raise ValueError('Invalid benchmark inputs or repetition counts')
    if any(s.image0.shape[:2] != (256, 256) or s.image1.shape[:2] != (256, 256)
           for s in samples):
        raise ValueError('This protocol requires two 256x256 images per pair')
    cuda = device.type == 'cuda'
    if cuda and require_exclusive and physical_gpu is None:
        raise ValueError('Explicit physical GPU index/UUID is required')
    def synchronize():
        if cuda: torch.cuda.synchronize(device)
    def check():
        if cuda and require_exclusive: gpu_exclusive(physical_gpu)
    def run(sample):
        inputs = prepare_inputs(sample, device)
        prediction = forward_fn(model, inputs)
        p, q, c = _prediction_numpy(prediction)
        h, w = sample.image0.shape[:2]
        p, q, _, _ = filter_initial_matches(p, q, c,
            mask0=sample.mask0, mask1=sample.mask1, width=w, height=h)
        output, estimated, status = common_affine_output(p, q)
        del prediction, inputs
        return len(output), status
    records = []
    loop_seconds = 0.
    allocated, reserved = 0., 0.
    with evaluation_mode(model):
        check()
        for round_id in range(rounds):
            check()
            for sample in samples:
                for _ in range(warmup): run(sample)
                synchronize()
                if cuda: torch.cuda.reset_peak_memory_stats(device)
                group_start = time.perf_counter()
                for repeat in range(repeats):
                    synchronize()
                    start = time.perf_counter()
                    output_count, status = run(sample)
                    synchronize()
                    records.append(dict(pair_id=str(sample.pair_id),
                        round=round_id, repeat=repeat,
                        E2E_ms=(time.perf_counter() - start) * 1000,
                        accepted_matches=output_count, status=status))
                loop_seconds += time.perf_counter() - group_start
                if cuda:
                    allocated = max(allocated,
                        torch.cuda.max_memory_allocated(device) / 2**20)
                    reserved = max(reserved,
                        torch.cuda.max_memory_reserved(device) / 2**20)
            check()
    milliseconds = np.asarray([r['E2E_ms'] for r in records])
    return dict(Speed_FPS=len(records) / loop_seconds,
        measurements=len(records), timed_serial_loop_seconds=loop_seconds,
        E2E_ms_median=float(np.median(milliseconds)),
        E2E_ms_mean=float(milliseconds.mean()),
        E2E_ms_P90=float(np.quantile(milliseconds, .9)),
        peak_allocated_MiB=allocated if cuda else None,
        peak_reserved_MiB=reserved if cuda else None,
        device=str(device), physical_gpu=physical_gpu,
        exclusive_GPU_checked=bool(cuda and require_exclusive),
        CPU_exclusive=False,
        GPU_metadata=gpu_metadata(physical_gpu) if cuda and physical_gpu is not None else None,
        records=records)


def table_row(name, accuracy, parameters, flops, speed):
    """These records must describe the same checkpoint/prediction chain."""
    return {'Method': str(name), 'SR (%)': accuracy['SR_percent'],
            'NCM': accuracy['NCM'], 'Recall (%)': accuracy['Recall_percent'],
            'Precision (%)': accuracy['Precision_percent'],
            'RMSE (pixel)': accuracy['RMSE_pixel'],
            'Params (M)': parameters['Params_M'], 'GFLOPs': flops['GFLOPs'],
            'Speed (FPS)': speed['Speed_FPS']}
