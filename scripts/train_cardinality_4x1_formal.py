"""Authorized independent K4/H1 formal run; reuse accepted1x1 training/evaluation."""
import argparse
import json
from pathlib import Path

import torch

from scripts.train_cardinality_1x1 import run_training
from scripts.train_cardinality_4x1 import Runtime as PreparedRuntime
from scripts.smoke_four_branch_100 import model_state
from scripts.check_four_branch_zero_update import state_sha
from sdgm.cardinality_control import load_single_zero,prepared_reference,sha256
from sdgm.cardinality_zero_update import verify_sources
from sdgm.cardinality_formal_audit import validate_formal
from sdgm.four_branch_smoke_audit import object_digest


def read(path):return json.loads(Path(path).read_text())


class Runtime(PreparedRuntime):
    def __init__(self,cfg):
        canonical=read('configs/cardinality_4x1_20261203.json');single=read(cfg['ablation']['reference_single_config'])
        validate_formal(cfg,canonical,single)
        sources={v['path']:v['sha256'] for v in cfg['checkpoints'].values()}
        gcfg=read(cfg['generator_config']);teacher=gcfg['semantics']['teacher']
        sources[teacher['weights_path']]=teacher['weights_sha256']
        sources[cfg['ablation']['zero_initialization_path']]=cfg['ablation']['zero_initialization_sha256']
        sources[cfg['ablation']['prepared_initialization_path']]=read('artifacts/cardinality_4x1_20261203/real_teacher_zero_update_check.json')['initial_checkpoint_sha256']
        verify_sources(sources)  # Fail before constructing models or reading images.
        super().__init__(cfg)
        zero=prepared_reference(canonical,load_single_zero(cfg['ablation']['zero_initialization_path'],cfg['ablation']['zero_initialization_sha256']))
        assert object_digest(model_state(self.wrapper))==object_digest(zero['model'])
        assert self.frozen_before==zero['frozen_state_hashes']
        self.paired_schedule=[json.loads(s) for s in Path('artifacts/cardinality_1x1_20261203/run/schedule.jsonl').read_text().splitlines()]
        assert len(self.paired_schedule)==5000
        self.formal_data_loops=0
        cp=cfg['checkpoints']
        refs=dict(structure=torch.load(cp['structure']['path'],map_location='cpu',weights_only=False)['model'],
                  context=torch.load(cp['context']['path'],map_location='cpu',weights_only=False)['head'],
                  locator128_256=torch.load(cp['locator128_256']['path'],map_location='cpu',weights_only=False)['locators'][cfg['locator_mode']],
                  region_generator=torch.load(cp['region']['path'],map_location='cpu',weights_only=False)['router'],
                  mature_legacy_eval=torch.load(cp['legacy_refiner']['path'],map_location='cpu',weights_only=False)['head'],
                  teacher={'backbone.'+k:v for k,v in torch.load(teacher['weights_path'],map_location='cpu',weights_only=True).items()})
        audit=[]
        for name,module in self.frozen(self.wrapper).items():
            current=module.state_dict();assert current.keys()==refs[name].keys()
            for key,value in current.items():
                reference=refs[name][key]
                assert value.dtype==reference.dtype and value.shape==reference.shape and torch.equal(value.cpu(),reference.cpu()),name+'.'+key
                audit.append(dict(module=name,name=key,shape=list(value.shape),dtype=str(value.dtype),exact=True,
                                  source_digest=object_digest(reference),loaded_digest=object_digest(value)))
        assert len(audit)==264
        out=Path(cfg['output'])
        (out/'frozen_tensor_load_audit.json').write_text(json.dumps(dict(all_exact=True,tensors=audit,state_sha256=self.frozen_before),indent=2)+'\n')
        self.assert_frozen(self.wrapper,hashes=True)

    def initial_reference(self,cfg,parent):
        canonical=read('configs/cardinality_4x1_20261203.json')
        validate_formal(cfg,canonical,read(cfg['ablation']['reference_single_config']))
        zero=load_single_zero(cfg['ablation']['zero_initialization_path'],cfg['ablation']['zero_initialization_sha256'])
        assert zero['config']==read(cfg['ablation']['reference_single_config'])
        initial=prepared_reference(canonical,zero)
        self.sources[cfg['ablation']['prepared_initialization_path']]=sha256(cfg['ablation']['prepared_initialization_path'])
        return initial

    def run_batch(self):
        result=super().run_batch()
        if self.phase=='train':
            meta=result[-1];index=self.formal_data_loops
            if index<len(self.paired_schedule):
                old=self.paired_schedule[index]
                assert meta['sample_ids']==old['sample_ids'] and meta['candidate_methods']==old['candidate_methods']
                assert meta['full_candidate_fingerprint']==old['full_candidate_fingerprint']
                assert self.train.epoch==old['epoch']
            self.formal_data_loops+=1
        return result

    def assert_frozen(self,wrapper,hashes=False):
        super().assert_frozen(wrapper,hashes=hashes)
        for name,module in self.frozen(wrapper).items():assert all(not child.training for child in module.modules()),name


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/cardinality_4x1_formal_20261204.json')
    p.add_argument('--source-manifest',required=True);args=p.parse_args()
    cfg=read(args.config);validate_formal(cfg,read('configs/cardinality_4x1_20261203.json'),read(cfg['ablation']['reference_single_config']))
    run_training(cfg,read(args.source_manifest),runtime_type=Runtime)


if __name__=='__main__':main()
