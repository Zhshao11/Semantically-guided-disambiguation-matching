"""Read-only same-slot, fixed-denominator stage and response diagnosis."""
import argparse
from collections import defaultdict,Counter
import json
from pathlib import Path

import numpy as np

from sdgm.io import save_json,save_csv
from sdgm.locator_validation_metrics import distribution,paired_family_difference
from sdgm.raw_lineage import sha256_file


def slot_store():return dict(count=0,old_hits=0,new_hits=0,retained=0,lost=0,added=0,unchanged_miss=0,
    lost_due_invalid=0,lost_with_coordinate_valid=0,valid_common=0,old_error=[],new_error=[],delta=[],
    improved=0,worsened=0,unchanged=0)


def finish_slot(v):
    return {**{k:x for k,x in v.items() if k not in ['old_error','new_error','delta']},
        'old_common_error':distribution(np.concatenate(v['old_error']) if v['old_error'] else []),
        'new_common_error':distribution(np.concatenate(v['new_error']) if v['new_error'] else []),
        'same_slot_delta':distribution(np.concatenate(v['delta']) if v['delta'] else [])}


def summarize(config_path,output):
    cfg=json.loads(Path(config_path).read_text());root=Path(cfg['output']);stage=root/'stages';out=Path(output)
    if out.exists():raise FileExistsError('New summary output required')
    completion=json.loads((stage/'completion.json').read_text());anchor=json.loads((root/'legacy_anchor/completion.json').read_text())
    if completion['pairs']!=952 or not completion['full_path_exactly_matches_archived_U_late'] or not anchor['reproduced']:raise ValueError('Requires full exact baseline replay and old anchor')
    rows=json.loads((stage/'per_pair.json').read_text());kinds=cfg['interventions']
    bykind={k:[r for r in rows if r['intervention']==k] for k in kinds}
    thresholds=cfg['thresholds_px'];metrics={k:{t:dict(slots=0,hits=0,queries=0,source_hits=0) for t in thresholds} for k in kinds}
    transitions={name:{t:slot_store() for t in thresholds} for name in ['coarse_to128','128_to256','coarse_tofull']}
    source_transitions={name:{t:dict(queries=0,old_hits=0,new_hits=0,retained=0,lost=0,added=0) for t in thresholds} for name in transitions}
    spatial={k:{t:dict(source_total=np.zeros((4,4),int),source_hits=np.zeros((4,4),int),target_total=np.zeros((4,4),int),target_hits=np.zeros((4,4),int)) for t in thresholds} for k in kinds}
    response={scale:defaultdict(lambda:dict(count=0,inside=0,supported=0,reachable=0,peak_near3=0,
        peak_tied=0,any_tied_peak_near3=0,all_tied_peaks_near3=0,gt_neighbor_available=0,gt_neighborhood_reaches_global_max=0,mass=[],peak_distance=[],prediction_error=[],valid_sample_count=[],partial_window=0,move_magnitude=[])) for scale in ['128','256']}
    intervention_valid_counts={k:0 for k in kinds};error={k:[] for k in kinds};reachable_errors={s:[] for s in ['128','256']};pair_metrics=[]
    for i,file in enumerate(json.loads((stage/'pair_state_files.json').read_text())):
        p=stage/file['path']
        if sha256_file(p)!=file['sha256']:raise ValueError('Pair states changed')
        with np.load(p,allow_pickle=False) as z:a={key:z[key] for key in z.files}
        base=a['candidate_valid']&a['gt_valid'][:,None];source=a['source_xy'];gt=a['gt_xy']
        xy=a['intervention_xy256'];valid=a['intervention_valid256'];err=np.linalg.norm(xy.astype(float)-gt[None,:,None].astype(float),axis=-1)
        # Direct path must keep every original candidate geometry slot.
        if not np.array_equal(valid[0],a['candidate_valid']&a['source_valid'][:,None]):raise ValueError('Direct mask changed')
        if not np.array_equal(xy[0][valid[0]],a['candidate_xy_coarse'][valid[0]]):raise ValueError('Direct coordinates moved')
        if not np.array_equal(valid[1],a['intervention_valid128'][2]):raise ValueError('Only128 differs from normal128 support')
        for scale,idx in [('128',1),('256',2)]:
            keep=base&valid[idx]&a['response'+scale+'_gt_reachable'];reachable_errors[scale].append(err[idx][keep])
        for idx,kind in enumerate(kinds):
            intervention_valid_counts[kind]+=int((base&valid[idx]).sum());error[kind].append(err[idx][base&valid[idx]])
            for t in thresholds:
                hits=base&valid[idx]&(err[idx]<=t);sourcehit=hits.any(-1)&a['gt_valid'];m=metrics[kind][t]
                m['slots']+=int(base.sum());m['hits']+=int(hits.sum());m['queries']+=int(a['gt_valid'].sum());m['source_hits']+=int(sourcehit.sum())
                row=dict(pair_index=i,sample_id=str(a['sample_id']),family_id=str(a['family_id']),intervention=kind,threshold_px=t,
                    fixed_slots=int(base.sum()),hits=int(hits.sum()),fixed_sources=int(a['gt_valid'].sum()),source_hits=int(sourcehit.sum()))
                pair_metrics.append(row)
                for coordinates,prefix in [(source,'source'),(gt,'target')]:
                    x=np.floor(coordinates[:,0]/64).astype(int).clip(0,3);y=np.floor(coordinates[:,1]/64).astype(int).clip(0,3)
                    np.add.at(spatial[kind][t][prefix+'_total'],(y[a['gt_valid']],x[a['gt_valid']]),1)
                    np.add.at(spatial[kind][t][prefix+'_hits'],(y[sourcehit],x[sourcehit]),1)
        for name,old,new in [('coarse_to128',0,1),('128_to256',1,2),('coarse_tofull',0,2)]:
            common=base&valid[old]&valid[new];delta=err[new][common]-err[old][common]
            for t in thresholds:
                oh=base&valid[old]&(err[old]<=t);nh=base&valid[new]&(err[new]<=t);v=transitions[name][t]
                v['count']+=int(base.sum());v['old_hits']+=int(oh.sum());v['new_hits']+=int(nh.sum());v['retained']+=int((oh&nh).sum())
                v['lost']+=int((oh&~nh).sum());v['added']+=int((~oh&nh).sum());v['unchanged_miss']+=int((base&~oh&~nh).sum())
                v['lost_due_invalid']+=int((oh&~valid[new]).sum());v['lost_with_coordinate_valid']+=int((oh&valid[new]&~nh).sum())
                v['valid_common']+=int(common.sum());v['old_error'].append(err[old][common]);v['new_error'].append(err[new][common]);v['delta'].append(delta)
                v['improved']+=int((delta < -1e-4).sum());v['worsened']+=int((delta>1e-4).sum());v['unchanged']+=int((np.abs(delta)<=1e-4).sum())
                os=oh.any(-1)&a['gt_valid'];ns=nh.any(-1)&a['gt_valid'];s=source_transitions[name][t]
                s['queries']+=int(a['gt_valid'].sum());s['old_hits']+=int(os.sum());s['new_hits']+=int(ns.sum());s['retained']+=int((os&ns).sum());s['lost']+=int((os&~ns).sum());s['added']+=int((~os&ns).sum())
        for scale,old,new in [('128',0,1),('256',1,2)]:
            pref='response'+scale+'_';eligible=base&(valid[0] if scale=='128' else valid[1])
            groups=dict(all_initial=base,actual_input_valid=eligible,
                old3_hit=eligible&(err[old]<=3),old3_lost=eligible&(err[old]<=3)&(~valid[new]|(err[new]>3)),
                new3_added=eligible&(~valid[old]|(err[old]>3))&valid[new]&(err[new]<=3),
                gt_inside_and_supported=eligible&a[pref+'gt_reachable'],
                full_query_support=eligible&(a[pref+'valid_sample_count']==81),
                partial_query_support=eligible&(a[pref+'valid_sample_count']<81),
                old3_lost_fullquery=eligible&(err[old]<=3)&(~valid[new]|(err[new]>3))&(a[pref+'valid_sample_count']==81),
                old3_lost_partialquery=eligible&(err[old]<=3)&(~valid[new]|(err[new]>3))&(a[pref+'valid_sample_count']<81))
            for name,mask in groups.items():
                r=response[scale][name];r['count']+=int(mask.sum())
                r['valid_sample_count'].append(a[pref+'valid_sample_count'][mask]);r['partial_window']+=int((mask&(a[pref+'valid_sample_count']<81)).sum())
                r['move_magnitude'].append(np.linalg.norm(xy[new]-xy[old],axis=-1)[mask])
                r['inside']+=int((mask&a[pref+'window_gt_inside']).sum())
                r['supported']+=int((mask&a[pref+'gt_native_feature_supported']&a[pref+'gt_lattice_supported']).sum())
                r['reachable']+=int((mask&a[pref+'gt_reachable']).sum())
                available=mask&a[pref+'peak_available'];r['peak_near3']+=int((available&(a[pref+'peak_gt_distance']<=3)).sum());r['peak_tied']+=int((available&(a[pref+'peak_tie_count']>1)).sum())
                r['any_tied_peak_near3']+=int((available&(a[pref+'nearest_tied_peak_gt_distance']<=3)).sum());r['all_tied_peaks_near3']+=int((available&(a[pref+'farthest_tied_peak_gt_distance']<=3)).sum())
                neighbor=mask&a[pref+'gt_neighborhood_available'];r['gt_neighbor_available']+=int(neighbor.sum())
                margin=a[pref+'gt_vs_max_margin'];r['gt_neighborhood_reaches_global_max']+=int((neighbor&(margin>=-cfg['response_tie_atol'])).sum())
                r['mass'].append(a[pref+'gt_neighborhood_probability_mass'][mask]);r['peak_distance'].append(a[pref+'peak_gt_distance'][available]);r['prediction_error'].append(err[new][mask&valid[new]])
    for scale,groups in response.items():
        for name,r in groups.items():
            for key in ['mass','peak_distance','prediction_error','valid_sample_count','move_magnitude']:r[key]=distribution(np.concatenate(r[key]) if r[key] else [])
    registration=[];pairs=[]
    for kind,rr in bykind.items():
        registration.append(dict(intervention=kind,pairs=len(rr),successes=sum(r['success_le3px'] for r in rr),
            success_rate=sum(r['success_le3px'] for r in rr)/len(rr),operational_invalid=sum(not r['final_valid'] for r in rr),
            failure_stage=dict(Counter(r['failure_stage'] for r in rr)),conditional_rmse=distribution([r['rmse_px'] for r in rr if r['rmse_px'] is not None]),
            conditional_valid_candidate_error=distribution(np.concatenate(error[kind])),valid_slots=intervention_valid_counts[kind],
            fit_eligible=sum(r['fit_eligible_count'] for r in rr),robust_inliers=sum(r['robust_inlier_count'] or 0 for r in rr),
            backend_calls=sum(r['backend_calls'] for r in rr)))
    for new,old in [('only128','coarse_passthrough'),('full128_256','only128'),('full128_256','coarse_passthrough')]:
        pairs.append(dict(new=new,old=old,**paired_family_difference(bykind[old],bykind[new],cfg['bootstrap']['seed'],cfg['bootstrap']['replicates'])))
    spatial_json={k:{str(t):{key:array.tolist() for key,array in item.items()} for t,item in v.items()} for k,v in spatial.items()}
    result=dict(completed=True,pairs=952,initial_denominator='original candidate geometric valid AND original GT supported source,unchanged across interventions',
        thresholds={k:{str(t):v for t,v in item.items()} for k,item in metrics.items()},
        slot_transitions={name:{str(t):finish_slot(v) for t,v in item.items()} for name,item in transitions.items()},
        source_transitions={name:{str(t):v for t,v in item.items()} for name,item in source_transitions.items()},
        reachable_valid_error={s:distribution(np.concatenate(v)) for s,v in reachable_errors.items()},
        response_groups={s:dict(v) for s,v in response.items()},spatial4x4=spatial_json,
        registration=registration,registration_pairing=pairs,legacy_anchor=anchor,contracts=completion,
        opportunity_is_not_response_correctness=True,intervention_not_deployable=True,optimizer_updates=0)
    out.mkdir(parents=True);save_json(out/'summary.json',result);save_csv(out/'per_pair_local_coverage.csv',pair_metrics)
    save_csv(out/'registration.csv',[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in registration])
    render(out,spatial,metrics)
    print(json.dumps(dict(completed=True,successes={r['intervention']:r['successes'] for r in registration},legacy_success=anchor['successes'])),flush=True)


def render(out,spatial,metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['coarse_passthrough','only128','full128_256'];fig,axes=plt.subplots(2,3,figsize=(13,8))
    for col,name in enumerate(names):
        for row,side in enumerate(['source','target']):
            b=spatial[name][3.];hit=b[side+'_hits'];total=b[side+'_total'];rate=np.divide(hit,total,out=np.zeros_like(hit,dtype=float),where=total>0)
            image=axes[row,col].imshow(rate*100,vmin=0,vmax=25,cmap='Blues')
            for y in range(4):
                for x in range(4):axes[row,col].text(x,y,f'{hit[y,x]}/{total[y,x]}\n{rate[y,x]*100:.1f}%',ha='center',va='center',fontsize=7)
            axes[row,col].set(title=name+' '+side+' coords',xlabel='original x bins',ylabel='original y bins')
    fig.colorbar(image,ax=axes.ravel().tolist(),label='At least one candidate <=3px per fixed GT source (%)')
    fig.suptitle('Fixed source denominators; 4x4 spatial distribution; diagnostic only');fig.savefig(out/'spatial3px_source_target.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));x=np.arange(3)
    for offset,t in enumerate([3.,4.,8.]):
        values=[100*metrics[name][t]['source_hits']/metrics[name][t]['queries'] for name in names]
        ax.bar(x+(offset-1)*.23,values,width=.23,label=str(int(t))+'px')
    ax.set_xticks(x,['coarse','128 only','128+256']);ax.set(ylabel='Fixed-query oracle coverage (%)',title='Coordinate stages; invalid counts as uncovered');ax.legend();fig.tight_layout();fig.savefig(out/'stage_oracle_coverage.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/u_late_stage_diagnostic.json');p.add_argument('--output',required=True);a=p.parse_args();summarize(a.config,a.output)
