"""Full frozen train/development readers and resumable sampling, no sealed reads."""
import copy
import json
from pathlib import Path

import cv2
import torch

from .os_family_data import OSFamilyDataset, _load_native
from .raw_lineage import sha256_file


def read_splits(root,config):
    root=Path(root);receipt=json.loads((root/'freeze_receipt.json').read_text());splits={};hashes={}
    for split,label in [('train','train'),('val','development')]:
        path=root/('native256_'+split+'.jsonl');digest=sha256_file(path)
        assert digest==receipt['frozen_files'][path.name]==config[label+'_manifest_sha256']
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows)==config[label+'_pairs'] and len({r['family_id'] for r in rows})==config[label+'_families']
        assert all(r['split']==split and r['native_size']==256 for r in rows)
        assert len({r['sample_id'] for r in rows})==len(rows)
        splits[split]=rows;hashes[str(path)]=digest
    overlaps={}
    for key in ['sample_id','family_id','joint_pixel_sha256']:
        overlaps[key]=len({r[key] for r in splits['train']}&{r[key] for r in splits['val']})
    overlaps['paired_paths']=len({(r['optical_path'],r['sar_path']) for r in splits['train']}&{(r['optical_path'],r['sar_path']) for r in splits['val']})
    assert not any(overlaps.values()),overlaps
    return splits,dict(manifest_sha256=hashes,overlaps=overlaps,geographic_independence_proven=False)


class _LazyArrays:
    def __init__(self,records):self.records=records
    def __getitem__(self,index):return _load_native(self.records[index])


class FullSplit(OSFamilyDataset):
    """Reuse the original __getitem__/transform_record; lazy only at raw loading."""
    def __init__(self,records,parent,split,training):
        assert split in ['train','val'] and not (split=='val' and training)
        self.records=copy.deepcopy(records);self.config=copy.deepcopy(parent)
        self.split=split;self.training=training;self.epoch=0
        self.arrays=_LazyArrays(self.records)
        cv2.setNumThreads(1)


class FullSampler:
    def __init__(self,length,batch_size,seed):
        self.length=length;self.batch_size=batch_size;self.epoch=0;self.cursor=0;self.order=[]
        self.generator=torch.Generator(device='cpu').manual_seed(seed)

    def next(self):
        if self.cursor==len(self.order):
            self.epoch+=1;self.order=torch.randperm(self.length,generator=self.generator).tolist();self.cursor=0
        ids=self.order[self.cursor:self.cursor+self.batch_size];self.cursor+=len(ids)
        return self.epoch,ids

    def state_dict(self):
        return dict(length=self.length,batch_size=self.batch_size,epoch=self.epoch,cursor=self.cursor,
                    order=list(self.order),generator=self.generator.get_state())

    def load_state_dict(self,state):
        assert self.length==state['length'] and self.batch_size==state['batch_size']
        self.epoch=state['epoch'];self.cursor=state['cursor'];self.order=list(state['order'])
        self.generator.set_state(state['generator'].cpu())
