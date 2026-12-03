"""Prepared K4/H1 runner. Locked false authorization stops BEFORE model/data/optimizer."""
import argparse
import json
from pathlib import Path

from scripts.train_cardinality_1x1 import Runtime as SingleRuntime,run_training
from sdgm.cardinality_control import load_single_zero,native_grid_identity,original_four_inputs,prepared_reference,sha256


class Runtime(SingleRuntime):
    def initial_reference(self,cfg,parent):
        zero=load_single_zero(cfg['ablation']['zero_initialization_path'],cfg['ablation']['zero_initialization_sha256'])
        assert zero['config']==json.loads(Path(cfg['ablation']['reference_single_config']).read_text())
        assert zero['generator_config']==json.loads(Path('configs/cardinality_1x1_generator.json').read_text())
        prepared=prepared_reference(cfg,zero)
        path=cfg['ablation']['prepared_initialization_path'];self.sources[path]=sha256(path)
        return prepared

    def candidate_view(self,full):
        return original_four_inputs(full)

    def inputs(self,batch,pyramid):
        full,meta=super().inputs(batch,pyramid)
        assert full['candidate_xy'].shape[2]==4
        assert meta['candidate_fingerprint']==meta['full_candidate_fingerprint']
        meta.update({k:v.tolist() for k,v in native_grid_identity(full).items()})
        return full,meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/cardinality_4x1_20261203.json')
    p.add_argument('--source-manifest',default='execution_source.json');args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    # Do not even read a deployment manifest, images or model on a denied run.
    if not cfg.get('training_authorized',False) or not cfg.get('development_evaluation_authorized',False):
        raise PermissionError('K4/H1 is prepared for review only; no training authorized')
    source=json.loads(Path(args.source_manifest).read_text())
    run_training(cfg,source,runtime_type=Runtime)


if __name__=='__main__':main()
