"""Three U-late coordinate interventions against exact archived A/H slots.

Full normal128/256 evidence is recorded once. No training, threshold search or
new proposal generation. Authentic legacy anchor must reproduce first.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from sdgm.continuation_diagnostics import state_digest
from sdgm.deferred_contracts import HypothesisBank
from sdgm.deferred_pipeline import run_prepared,synchronize
from sdgm.io import save_json
from sdgm.locator_stage_evidence import response_diagnostics
from sdgm.locator_stage_intervention import StageIntervention
from sdgm.raw_lineage import sha256_file
from scripts.evaluate_shared_locator_nine import preflight,pack_route,numpy,BANK_KEYS,POOL_KEYS


@torch.no_grad()
def run(config_path,phase='run'):
    torch.optim.Optimizer.__init__=lambda *a,**k:(_ for _ in ()).throw(RuntimeError('No optimizer in stage diagnosis'))
    cfg=json.loads(Path(config_path).read_text());base=Path(cfg['output'])
    anchor=json.loads((base/'legacy_anchor/completion.json').read_text())
    if not anchor['reproduced']:raise RuntimeError('Resolve legacy protocol before stage analysis')
    nine=json.loads(Path(cfg['nine_config']).read_text());out=base/('stages_pilot' if phase=='pilot' else 'stages')
    if out.exists():raise FileExistsError('New stage output required')
    out.mkdir(parents=True);(out/'pair_states').mkdir();save_json(out/'locked_protocol.json',cfg)
    model,legacy,locators,view,pipeline,numerics,foundation,device=preflight(nine,out)
    locator=locators['U'];locator.eval()
    from sdgm.deferred_pipeline import prepare_matching
    before={name:state_digest(module.state_dict()) for name,module in dict(model=model,legacy=legacy,U=locator).items()}
    source_paths=[config_path,cfg['nine_config'],'scripts/diagnose_u_late_stages.py','sdgm/locator_stage_intervention.py','sdgm/locator_stage_evidence.py',
        'sdgm/deferred_pipeline.py','sdgm/deferred_locator_adaptation.py','sdgm/deferred_refinement.py','sdgm/deferred_geometry.py',
        'sdgm/deferred_locator_training.py','sdgm/multicandidate_geometry.py']
    sources={p:sha256_file(p) for p in source_paths};save_json(out/'sources_before.json',sources)
    old_files=json.loads(Path(cfg['fixed_nine_root'],'pair_state_files.json').read_text());identities=json.loads(Path(cfg['fixed_nine_root'],'candidate_pool_identity.json').read_text())
    methods=json.loads(Path(cfg['fixed_nine_root'],'method_order.json').read_text());u_index=methods.index('U-late')
    records=[];files=[];maximum_roundtrip=0.;replay_exact_all=True;tick=time.perf_counter()
    loader=DataLoader(view,batch_size=1,shuffle=False)
    for pair,batch in enumerate(loader):
        if phase=='pilot' and pair>=2:break
        batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
        prepared=prepare_matching(model,locator,batch['optical'],batch['sar'],batch['source_support'],batch['target_support'],batch['id'],locator.config)
        oldpath=Path(cfg['fixed_nine_root'])/old_files[pair]['path']
        if sha256_file(oldpath)!=old_files[pair]['sha256']:raise ValueError('Fixed old candidate states changed')
        with np.load(oldpath,allow_pickle=False) as z:old={k:z[k] for k in z.files}
        for key in BANK_KEYS:np.testing.assert_array_equal(numpy(getattr(prepared.bank,key)[0]),old[key])
        if str(old['sample_id'])!=batch['id'][0]:raise ValueError('Archived sample order mismatch')
        pool=HypothesisBank(torch.tensor(old['hypothesis_affine_coarse'][None],device=device),
            torch.tensor(old['hypothesis_valid'][None],device=device),torch.tensor(old['hypothesis_id'][None],device=device),
            (dict(exact_fixed_archived_nine_pool=True),)).validate(1)
        # No sampler may be called: pool is passed unchanged to all three paths.
        stored={k:old[k] for k in BANK_KEYS+POOL_KEYS};stored.update(gt_xy=old['gt_xy'],gt_valid=old['gt_valid'],gt_matrix=old['gt_matrix'],
            sample_id=old['sample_id'],family_id=old['family_id'])
        results={};arrs={};pair_rows=[]
        for kind in cfg['interventions']:
            wrapper=StageIntervention(locator,kind,cfg['coordinate_roundtrip_tolerance_px'])
            synchronize(device);start=time.perf_counter()
            result=run_prepared(prepared,wrapper,'multi_late_shared',locator.config,numerics,foundation['geometry'],pool=pool)
            synchronize(device);elapsed=time.perf_counter()-start
            arrays,row,gt,gtvalid=pack_route(prepared,result,batch,nine,dict(complete_seconds=elapsed,**result['timings']))
            row.update(pair_index=pair,intervention=kind,sample_id=batch['id'][0],family_id=batch['family_id'][0],
                timed_scope='post shared preparation diagnostic;not independent full inference cost')
            results[kind]=result;arrs[kind]=arrays;pair_rows.append(row)
            for stage in ['128','256']:maximum_roundtrip=max(maximum_roundtrip,result['stage'+stage]['diagnostics'].get('roundtrip_max_abs_px',0.))
        direct=results['coarse_passthrough'];only=results['only128'];full=results['full128_256']
        if not torch.equal(direct['refined_valid'],prepared.bank.effective_valid):raise RuntimeError('Direct path changed original validity')
        if not torch.equal(direct['stage256']['refined_xy'][prepared.bank.effective_valid],prepared.bank.candidate_xy_coarse[prepared.bank.effective_valid]):raise RuntimeError('Zero delta moved coarse coordinates')
        if not torch.equal(only['refined_valid'],full['stage128']['refined_valid']):raise RuntimeError('only128 bypass changed128 mask')
        torch.testing.assert_close(only['stage256']['refined_xy'],full['stage128']['refined_xy'],atol=0,rtol=0)
        for key,actual in [('xy128',full['stage128']['refined_xy'][0]),('xy256',full['stage256']['refined_xy'][0]),
                           ('valid128',full['stage128']['refined_valid'][0]),('valid256',full['refined_valid'][0]),
                           ('final_affine',full['final_affine'][0]),('final_valid',full['final_valid'][0])]:
            np.testing.assert_array_equal(numpy(actual),old[key][u_index])
        for key in arrs[cfg['interventions'][0]]:stored['intervention_'+key]=np.stack([arrs[k][key] for k in cfg['interventions']])
        stored.update(normal_delta128=numpy(full['stage128']['delta_xy'][0]),normal_delta256=numpy(full['stage256']['delta_xy'][0]),
            normal_delta256_soft=numpy(full['stage256']['diagnostics']['predicted_xy_unmasked'][0]-full['stage256']['diagnostics']['query_centers'][0]-full['stage256']['diagnostics']['continuous_residual_xy'][0]),
            normal_residual256=numpy(full['stage256']['diagnostics']['continuous_residual_xy'][0]))
        gt_tensor=torch.tensor(old['gt_xy'][None],device=device);gtmask=torch.tensor(old['gt_valid'][None],device=device)
        for stage in ['128','256']:
            state=full['stage'+stage]
            evidence=response_diagnostics(state,prepared.stage_features[stage]['sar'],gt_tensor,gtmask,
                cfg['response_gt_neighborhood_px'],cfg['response_tie_atol'])
            for key,value in evidence.items():stored['response'+stage+'_'+key]=numpy(value[0])
            stored['normal_error'+stage]=np.linalg.norm(old['xy'+stage][u_index].astype(np.float64)-old['gt_xy'][:,None].astype(np.float64),axis=-1)
            if pair<4:
                for key in ['clean_cost','probability','sample_valid']:stored['example_response'+stage+'_'+key]=numpy(state['diagnostics'][key][0])
        stored['coarse_error']=np.linalg.norm(old['candidate_xy_coarse'].astype(np.float64)-old['gt_xy'][:,None].astype(np.float64),axis=-1)
        file=out/'pair_states'/f'{pair:04d}.npz';np.savez_compressed(file,**stored)
        files.append(dict(path=str(file.relative_to(out)),sha256=sha256_file(file),pair_index=pair,sample_id=batch['id'][0]))
        records.extend(pair_rows)
        if (pair+1)%25==0 or phase=='pilot':
            save_json(out/'progress.json',dict(pairs=pair+1,total=952))
            print(json.dumps(dict(phase=phase,stage_pairs=pair+1,total=952)),flush=True)
        del results,arrs,prepared,stored
    after={name:state_digest(module.state_dict()) for name,module in dict(model=model,legacy=legacy,U=locator).items()}
    if before!=after or sources!={p:sha256_file(p) for p in sources}:raise RuntimeError('Frozen state or code changed')
    save_json(out/'per_pair.json',records);save_json(out/'pair_state_files.json',files)
    save_json(out/'sources_after.json',sources);save_json(out/'frozen_before_after.json',dict(before=before,after=after))
    save_json(out/'completion.json',dict(completed=True,phase=phase,pairs=len(files),routes=3,
        full_path_exactly_matches_archived_U_late=True,coarse_and_hypothesis_identities_unchanged=True,
        zero_delta_output_bitwise_unchanged=True,max_coordinate_roundtrip_error_px=maximum_roundtrip,
        original_geometric_mask_preserved_in_direct=True,normal_masks_not_restored=True,
        optimizer_created=False,optimizer_updates=0,training=False,OS_final_test=False,UBCv2=False,
        elapsed_seconds=time.perf_counter()-tick))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/u_late_stage_diagnostic.json');p.add_argument('--phase',choices=['pilot','run'],default='pilot');a=p.parse_args();run(a.config,a.phase)
