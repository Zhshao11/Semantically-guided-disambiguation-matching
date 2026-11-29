"""Standalone native256 grayscale pair registration; no label or GT inputs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from sdgm.coarse import StructuralRetriever
from sdgm.context_descriptors import ContextDescriptorHead,orthogonal_projection
from sdgm.io import save_json
from sdgm.local_refinement import LocalEvidenceRefiner
from sdgm.matching_foundation import run_matching
from sdgm.raw_lineage import sha256_file


def image_tensor(path,device):
    image=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if image is None or image.shape!=(256,256) or image.dtype!=np.uint8:
        raise ValueError('Current development weights require native256 uint8 single-band images; no implicit resize/channel conversion')
    return torch.from_numpy(image)[None,None].float().to(device)/127.5-1


def mask_tensor(path,device):
    if path is None:return torch.ones(1,1,256,256,dtype=torch.bool,device=device)
    value=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if value is None or value.shape!=(256,256):raise ValueError('Explicit validity mask must match256x256')
    return torch.from_numpy(value>0)[None,None].to(device)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/matching_foundation.json')
    p.add_argument('--optical',required=True);p.add_argument('--sar',required=True);p.add_argument('--optical-mask');p.add_argument('--sar-mask')
    p.add_argument('--output',required=True);p.add_argument('--method',choices=['A','B','both'],default='both')
    args=p.parse_args();cfg=json.loads(Path(args.config).read_text());base=json.loads(Path(cfg['context_config']).read_text())
    output=Path(args.output)
    if output.exists():raise FileExistsError('Choose a new pair output folder')
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    device=torch.device(f"cuda:{cfg['cuda_device']}");torch.cuda.set_device(device)
    assert sha256_file(base['structural_checkpoint'])==base['structural_checkpoint_sha256']
    assert sha256_file(cfg['structure_context_checkpoint'])==cfg['structure_context_sha256']
    model=StructuralRetriever(temperature=.1,image_hw=(256,256)).to(device)
    model.load_state_dict(torch.load(base['structural_checkpoint'],map_location='cpu',weights_only=False)['model']);model.requires_grad_(False).eval()
    context=ContextDescriptorHead().to(device);context.load_state_dict(torch.load(cfg['structure_context_checkpoint'],map_location='cpu',weights_only=False)['head']);context.eval()
    projection=orthogonal_projection(base['projection_seed']).to(device)
    checkpoint=Path(cfg['output'])/'training/shared_refiner.pt'
    assert sha256_file(checkpoint)==json.loads((checkpoint.parent/'completion.json').read_text())['checkpoint_sha256']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False);assert saved['config']==cfg
    refiner=LocalEvidenceRefiner(cfg['refiner']).to(device);refiner.load_state_dict(saved['head']);refiner.eval()
    optical=image_tensor(args.optical,device);sar=image_tensor(args.sar,device)
    ss=mask_tensor(args.optical_mask,device);ts=mask_tensor(args.sar_mask,device);output.mkdir(parents=True)
    for method in (['A','B'] if args.method=='both' else [args.method]):
        result=run_matching(model,context,refiner,projection,optical,sar,ss,ts,method,cfg)
        save_json(output/(method+'_result.json'),dict(method=method,**result['final'],selection_reason=result['selection_reason'],
            optical_to_sar_direction=True,timings=result['timings'],retained_hypotheses=result['coarse_hypotheses'],
            selected_slots=result['selected_slots'].tolist(),selected_valid=result['selected_valid'].tolist(),selected_xy=result['selected_xy'].tolist(),
            refiner_sha256=sha256_file(checkpoint),input_sha256={s:sha256_file(v) for s,v in [('optical',args.optical),('sar',args.sar)]},
            default_masks='all pixels valid unless explicit mask provided; zero image values are not NoData',development_weights=True))
        np.savez_compressed(output/(method+'_candidates.npz'),coarse=result['candidates'],coarse_valid=result['candidate_valid'],refined=result['refined'],refined_valid=result['refined_valid'],local_probability=result['local_probability'])
        if result['final']['valid']:
            cv2.imwrite(str(output/(method+'_registered_sar.png')),np.clip((result['registered_sar']+1)*127.5,0,255).astype('uint8'))
            cv2.imwrite(str(output/(method+'_registered_valid.png')),result['registered_valid'].astype('uint8')*255)
    print(str(output),flush=True)


if __name__=='__main__':main()
