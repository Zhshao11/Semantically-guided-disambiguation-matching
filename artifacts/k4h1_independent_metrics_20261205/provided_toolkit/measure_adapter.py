"""Resource measurement via a user-supplied module:factory adapter."""
import argparse
import importlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', required=True, help='module:factory')
    parser.add_argument('--adapter-config', help='JSON configuration passed to factory')
    parser.add_argument('--gpu', help='physical NVIDIA UUID (preferred) or index; unset for CPU smoke test')
    parser.add_argument('--output', required=True)
    parser.add_argument('--accuracy', help='optional accuracy.json to combine all eight metrics')
    parser.add_argument('--name', default='my_method')
    parser.add_argument('--sample-manifest', default=str(Path(__file__).with_name('fixed24_samples.json')),
                        help='ordered fixed validation IDs; demo adapter alone bypasses this check')
    args = parser.parse_args()
    # Before importing torch or the adapter. UUID avoids CUDA/nvidia-smi index ambiguity.
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
        os.environ[key] = '4'
    import torch
    import cv2
    from registration_metrics import (benchmark_speed, count_parameters, gpu_exclusive,
        measure_flops, table_row)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(1)
    device = 'cuda:0' if args.gpu is not None else 'cpu'
    if args.gpu is not None:
        gpu_exclusive(args.gpu)
    module, factory = args.adapter.split(':')
    config = json.loads(Path(args.adapter_config).read_text()) if args.adapter_config else {}
    bundle = getattr(importlib.import_module(module), factory)(config, device)
    model, samples = bundle['model'], bundle['samples']
    if len(samples) != 24 or len({s.pair_id for s in samples}) != 24:
        raise ValueError('Supply exactly 24 distinct fixed validation pairs')
    if not bundle.get('metadata', {}).get('demo_only', False):
        expected = json.loads(Path(args.sample_manifest).read_text())['pair_ids']
        if [s.pair_id for s in samples] != expected:
            raise ValueError('Resource inputs differ from the fixed ordered validation manifest')
    if any(s.image0.dtype.name != 'uint8' or s.image1.dtype.name != 'uint8' for s in samples):
        raise ValueError('Timed preprocessing starts with CPU uint8 images')
    prepare, forward = bundle['prepare_inputs'], bundle['forward_fn']
    # Enforce declared settings after native model initialization as well.
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parameters = count_parameters(model)
    # Run timing before FLOPs instrumentation; keep this process free of optimizers.
    speed = benchmark_speed(model, samples, prepare, forward, device=device,
                            physical_gpu=args.gpu)
    flops = measure_flops(model, samples, prepare, forward, device=device,
        opaque_specs=bundle.get('opaque_specs', ()),
        opaque_ops_present=bundle.get('opaque_ops_present', False))
    result = dict(parameters=parameters, speed=speed, flops=flops,
        sample_ids=[s.pair_id for s in samples], adapter=args.adapter,
        metadata=bundle.get('metadata', {}),
        software=dict(torch=torch.__version__, cuda=torch.version.cuda,
                      opencv=cv2.__version__),
        settings=dict(cpu_threads=4, cv2_threads=1, batch_size=1,
            cudnn_benchmark=False, tf32=False, rounds=3, repeats=5, warmup=3))
    if args.accuracy:
        result['table_row'] = table_row(args.name,
            json.loads(Path(args.accuracy).read_text()), parameters, flops, speed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'resources.json').write_text(json.dumps(
        result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ['speed', 'flops']},
                     ensure_ascii=False, indent=2))
    print(json.dumps(dict(GFLOPs=flops['GFLOPs'], Speed_FPS=speed['Speed_FPS']), indent=2))


if __name__ == '__main__':
    main()
