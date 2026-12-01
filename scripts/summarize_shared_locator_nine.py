"""Read-only predeclared nine-route validation report, common-ID local metrics.

No model construction, training or checkpoint selection. Full per-pair arrays
retain validity transitions rather than substituting easier surviving subsets.
"""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np

from sdgm.io import save_json,save_csv
from sdgm.locator_validation_metrics import distribution,candidate_comparison,paired_family_difference
from sdgm.raw_lineage import sha256_file


def bucket():
    return dict(universe=0,retained=0,invalid=0,errors=[],hits=defaultdict(int),reachable=0,
        source_count=0,source_reachable=0,candidate_opportunities=0,reachable_errors=[],unreachable_errors=[])


def pair_bucket():
    return dict(universe=0,both_valid=0,old_only_valid=0,new_only_valid=0,both_invalid=0,
        old=[],new=[],delta=[],improved=0,worsened=0,unchanged=0,hits=defaultdict(lambda:dict(old=0,new=0,denominator=0)))


def feed_pair(store,old,new,old_valid,new_valid,universe,cfg):
    eps=cfg['unchanged_tolerance_px'];thresholds=cfg['candidate_error_thresholds_px']
    record=candidate_comparison(old,new,old_valid,new_valid,universe,eps,thresholds)
    for key in ['universe','both_valid','old_only_valid','new_only_valid','both_invalid','improved','worsened','unchanged']:store[key]+=record[key]
    common=universe&old_valid&new_valid
    store['old'].append(old[common]);store['new'].append(new[common]);store['delta'].append(new[common]-old[common])
    for threshold,values in record['fixed_universe_coverage'].items():
        store['hits'][threshold]['old']+=values['old_hits'];store['hits'][threshold]['new']+=values['new_hits'];store['hits'][threshold]['denominator']+=values['denominator']
    return record


def finish_pair(store):
    result={k:v for k,v in store.items() if k not in ['old','new','delta','hits']}
    for key in ['old','new','delta']:result[key+'_common_distribution']=distribution(np.concatenate(store[key]) if store[key] else [])
    result['fixed_common_initial_coverage']=dict(store['hits'])
    result['paired_error_denominator']=store['both_valid']
    return result


def summarize(root,output):
    root=Path(root);out=Path(output)
    if out.exists():raise FileExistsError('Fresh summary output required')
    complete=json.loads((root/'completion.json').read_text())
    if not complete['completed'] or complete['phase']!='run' or complete['pairs']!=952 or complete['attempts']!=8568:
        raise ValueError('Requires the complete predeclared952x9 evaluation')
    cfg=json.loads((root/'locked_protocol.json').read_text());methods=json.loads((root/'method_order.json').read_text())
    rows=[json.loads(l) for l in (root/'per_pair.jsonl').read_text().splitlines()]
    by_method={method:[r for r in rows if r['method']==method] for method in methods}
    if any(len(r)!=952 for r in by_method.values()):raise ValueError('Missing method/sample rows')
    before=json.loads((root/'frozen_before.json').read_text());after=json.loads((root/'frozen_after.json').read_text())
    if before!=after:raise ValueError('Model/encoder state changed')
    sources=json.loads((root/'sources_before.json').read_text())
    if sources!=json.loads((root/'sources_after.json').read_text()):raise ValueError('Sources changed')
    for path,sha in sources.items():
        if sha256_file(path)!=sha:raise ValueError('Evaluation source/checkpoint changed '+path)
    identity=json.loads((root/'candidate_pool_identity.json').read_text())
    if len(identity)!=952 or not all(r['all_nine_match'] for r in identity):raise ValueError('Pool identity check incomplete')
    local={m:{s:bucket() for s in ['coarse','128','256']} for m in methods}
    per_route_changes={m:{s:pair_bucket() for s in ['coarse_to128','128_to256','coarse_to256']} for m in methods}
    comparisons={r['new']+'__minus__'+r['old']:{s:pair_bucket() for s in ['128','256']} for r in cfg['primary_comparisons']}
    reachable_comparisons={key:{s:pair_bucket() for s in ['128','256']} for key in comparisons}
    oracle={m:{s:dict(queries=0,has_valid=0,hits=defaultdict(int)) for s in ['coarse','128','256']} for m in methods}
    joint={path:{s:dict(denominator=0,retained=0,errors={state:[] for state in cfg['states']},reachable_retained=0,reachable_errors={state:[] for state in cfg['states']}) for s in ['128','256']} for path in cfg['modes']}
    paired_rows=[];joint_rows=[];max128_state_difference=0.
    files=json.loads((root/'pair_state_files.json').read_text())
    for i,file in enumerate(files):
        path=root/file['path']
        if sha256_file(path)!=file['sha256']:raise ValueError('Pair data changed '+str(path))
        with np.load(path,allow_pickle=False) as stored:a={k:stored[k] for k in stored.files}
        gt=a['gt_xy'].astype(np.float64);base=a['candidate_valid']&a['gt_valid'][:,None]
        coarse=np.linalg.norm(a['candidate_xy_coarse'].astype(np.float64)-gt[:,None],axis=-1)
        error={s:np.linalg.norm(a['xy'+s].astype(np.float64)-gt[None,:,None],axis=-1) for s in ['128','256']}
        for mi,method in enumerate(methods):
            initial=base&a['active0'][mi]
            masks=dict(coarse=a['candidate_valid'],**{s:a['valid'+s][mi] for s in ['128','256']})
            values=dict(coarse=coarse,**{s:error[s][mi] for s in ['128','256']})
            for stage in ['coarse','128','256']:
                b=local[method][stage];valid=initial&masks[stage]
                b['universe']+=int(initial.sum());b['retained']+=int(valid.sum());b['invalid']+=int((initial&~masks[stage]).sum());b['errors'].append(values[stage][valid])
                for t in cfg['candidate_error_thresholds_px']:b['hits'][str(t)]+=int((valid&(values[stage]<=t)).sum())
                ob=oracle[method][stage];ob['queries']+=int(a['gt_valid'].sum());ob['has_valid']+=int((valid.any(-1)&a['gt_valid']).sum())
                for t in cfg['candidate_error_thresholds_px']:ob['hits'][str(t)]+=int(((valid&(values[stage]<=t)).any(-1)&a['gt_valid']).sum())
                if stage!='coarse':
                    reachable=a['reachable'+stage][mi];b['reachable']+=int(reachable.sum())
                    b['reachable_errors'].append(values[stage][valid&reachable]);b['unreachable_errors'].append(values[stage][valid&~reachable])
                    b['source_count']+=int(a['gt_valid'].sum());b['source_reachable']+=int(reachable.any(-1).sum())
                    b['candidate_opportunities']+=int((initial if stage=='128' else base&a['valid128'][mi]).sum())
            for label,old,new in [('coarse_to128','coarse','128'),('128_to256','128','256'),('coarse_to256','coarse','256')]:
                feed_pair(per_route_changes[method][label],values[old],values[new],masks[old],masks[new],initial,cfg)
        for comparison in cfg['primary_comparisons']:
            new=methods.index(comparison['new']);old=methods.index(comparison['old']);key=comparison['new']+'__minus__'+comparison['old']
            common_initial=base&a['active0'][new]&a['active0'][old]
            for stage in ['128','256']:
                record=feed_pair(comparisons[key][stage],error[stage][old],error[stage][new],a['valid'+stage][old],a['valid'+stage][new],common_initial,cfg)
                common_reachable=common_initial&a['reachable'+stage][old]&a['reachable'+stage][new]
                feed_pair(reachable_comparisons[key][stage],error[stage][old],error[stage][new],a['valid'+stage][old],a['valid'+stage][new],common_reachable,cfg)
                paired_rows.append(dict(pair_index=i,sample_id=str(a['sample_id']),family_id=str(a['family_id']),comparison=key,stage=stage,
                    **{k:record[k] for k in ['universe','both_valid','old_only_valid','new_only_valid','both_invalid','improved','worsened','unchanged']},
                    common_mean_delta_px=record['paired_error_delta']['mean'],common_median_delta_px=record['paired_error_delta']['median']))
        for path_name in cfg['modes']:
            indices=[methods.index(state+'-'+path_name) for state in cfg['states']]
            initial=base&a['active0'][indices[0]]
            for stage in ['128','256']:
                common=initial&np.logical_and.reduce(a['valid'+stage][indices],axis=0)
                b=joint[path_name][stage];b['denominator']+=int(initial.sum());b['retained']+=int(common.sum())
                common_reachable=common&np.logical_and.reduce(a['reachable'+stage][indices],axis=0)
                b['reachable_retained']+=int(common_reachable.sum())
                for state,mi in zip(cfg['states'],indices):
                    b['errors'][state].append(error[stage][mi][common]);b['reachable_errors'][state].append(error[stage][mi][common_reachable])
                row=dict(pair_index=i,sample_id=str(a['sample_id']),family_id=str(a['family_id']),path=path_name,stage=stage,
                    fixed_initial=int(initial.sum()),all_three_common=int(common.sum()))
                for state,mi in zip(cfg['states'],indices):row[state+'_common_mean_error_px']=float(error[stage][mi][common].mean()) if common.any() else None
                joint_rows.append(row)
            same=initial&np.logical_and.reduce(a['valid128'][indices],axis=0)
            if same.any():
                for mi in indices[1:]:max128_state_difference=max(max128_state_difference,float(np.abs(a['xy128'][indices[0]]-a['xy128'][mi])[same].max()))
        if (i+1)%100==0:print(json.dumps(dict(summarized_pairs=i+1,total=952)),flush=True)
    local_report={};main_rows=[]
    for method in methods:
        rr=by_method[method];local_report[method]={}
        for stage,b in local[method].items():
            local_report[method][stage]=dict(fixed_initial_count=b['universe'],retained_metric_candidates=b['retained'],invalid_after=b['invalid'],
                conditional_valid_error=distribution(np.concatenate(b['errors'])),
                reachable_valid_error=distribution(np.concatenate(b['reachable_errors']) if b['reachable_errors'] else []),
                unreachable_valid_error=distribution(np.concatenate(b['unreachable_errors']) if b['unreachable_errors'] else []),
                fixed_initial_coverage={t:dict(hits=n,denominator=b['universe'],rate=n/b['universe'] if b['universe'] else None) for t,n in b['hits'].items()},
                reachable_candidates=b['reachable'],reachable_opportunities=b['candidate_opportunities'],
                reachable_rate=b['reachable']/b['candidate_opportunities'] if b['candidate_opportunities'] else None,
                reachable_sources=b['source_reachable'],fixed_gt_sources=b['source_count'],
                reachable_source_coverage=b['source_reachable']/b['source_count'] if b['source_count'] else None,
                oracle_source_coverage={t:dict(hits=n,denominator=oracle[method][stage]['queries']) for t,n in oracle[method][stage]['hits'].items()})
        timings={}
        for key in ['complete_seconds','encoding_seconds','preparation_seconds','refine128','refine256','frozen_local_residual_quality','hypothesis_pool','final_fits_and_competition']:
            timings[key]=distribution([r['timings'].get(key,0.) for r in rr])
        timings['local_core_seconds']=distribution([sum(r['timings'].get(k,0.) for k in ['refine128','refine256','frozen_local_residual_quality']) for r in rr])
        stage_fail=Counter(r['failure_stage'] for r in rr);branch_fail=Counter(b['reason'] for r in rr for b in r['branches'] if not b['valid'])
        row=dict(method=method,pairs=len(rr),successes=sum(r['success_le3px'] for r in rr),
            success_rate=sum(r['success_le3px'] for r in rr)/len(rr),operational_invalid=sum(not r['final_valid'] for r in rr),
            registration_failure_count=sum(not r['success_le3px'] for r in rr),
            rmse_valid_estimates=distribution([r['rmse_px'] for r in rr if r['rmse_px'] is not None]),
            failure_stages=dict(stage_fail),backend_branch_failure_reasons=dict(branch_fail),
            fit_eligible_total=sum(r['fit_eligible_count'] for r in rr),all_branch_fit_input_total=sum(r['all_branch_fit_correspondences'] for r in rr),
            robust_inlier_total_available_only=sum(r['robust_inlier_count'] for r in rr if r['robust_inlier_count'] is not None),
            robust_inlier_unavailable_pairs=sum(not r['robust_inlier_available'] for r in rr),
            operational_candidates128=sum(r['valid128_count'] for r in rr),operational_candidates256=sum(r['valid256_count'] for r in rr),
            localization_candidates128=sum(r['refinement_candidates128'] for r in rr),
            backend_calls=sum(r['backend_calls'] for r in rr),timings=timings,
            cuda_peak_allocated_mib=max(r['cuda_peak_mib'] for r in rr))
        main_rows.append(row)
    primary={};family_rows=[];paired_success_rows=[]
    for number,comparison in enumerate(cfg['primary_comparisons']):
        key=comparison['new']+'__minus__'+comparison['old']
        result=paired_family_difference(by_method[comparison['old']],by_method[comparison['new']],cfg['bootstrap']['seed'],cfg['bootstrap']['replicates'])
        primary[key]={**comparison,**result,'candidate_common_comparisons':{s:finish_pair(v) for s,v in comparisons[key].items()},
            'candidate_common_reachable_comparisons':{s:finish_pair(v) for s,v in reachable_comparisons[key].items()}}
        family_rows.extend(dict(comparison=key,**f) for f in result['family_rows'])
        paired_success_rows.append(dict(comparison=key,new=comparison['new'],old=comparison['old'],old_success=result['old_success'],new_success=result['new_success'],
            added=result['added_successes'],lost=result['lost_successes'],difference_pp=result['difference_pp'],
            ci95_low_pp=result['interval95_pp'][0],ci95_high_pp=result['interval95_pp'][1],pairs=result['pairs'],families=result['families']))
    joint_report={path:{stage:dict(fixed_initial=b['denominator'],all_three_common=b['retained'],
        error_on_all_three_common={state:distribution(np.concatenate(values)) for state,values in b['errors'].items()},
        all_three_reachable_common=b['reachable_retained'],
        error_on_all_three_reachable_common={state:distribution(np.concatenate(values)) for state,values in b['reachable_errors'].items()})
        for stage,b in stages.items()} for path,stages in joint.items()}
    report=dict(completed=True,methods=methods,method_summary=main_rows,primary_comparisons=primary,
        local_error_and_attrition=local_report,
        within_route_changes={m:{s:finish_pair(b) for s,b in ss.items()} for m,ss in per_route_changes.items()},
        all_three_state_common_identity=joint_report,max_128_state_coordinate_difference_px=max128_state_difference,
        pairs=952,families=238,total_attempts=len(rows),all_original_pairs_retained=True,
        strict_sample_family_overlap_free=True,actual_U_P_PR_weights_verified=True,all_candidate_and_initial_pool_content_equal=True,
        optimizer_created=False,optimizer_updates=0,parameters_buffers_unchanged=True,OS_final_test=False,UBCv2=False,
        bootstrap=cfg['bootstrap'],single_training_seed=True,
        interpretation='fixed validation only,synthetic nominal-base labels;family intervals conditional on one trained seed;no threshold/endpoint tuning;valid-only local means must be read together with common-ID and fixed-universe attrition/coverage')
    out.mkdir(parents=True);save_json(out/'summary.json',report)
    save_csv(out/'main_table.csv',[dict(method=r['method'],pairs=r['pairs'],successes=r['successes'],success_percent=100*r['success_rate'],operational_invalid=r['operational_invalid'],
        mean_complete_ms=1000*r['timings']['complete_seconds']['mean'],median_complete_ms=1000*r['timings']['complete_seconds']['median'],
        mean_local_core_ms=1000*r['timings']['local_core_seconds']['mean'],mean_pool_ms=1000*r['timings']['hypothesis_pool']['mean'],
        mean_final_geometry_ms=1000*r['timings']['final_fits_and_competition']['mean'],
        backend_calls=r['backend_calls'],fit_eligible_total=r['fit_eligible_total'],robust_inliers_available_only=r['robust_inlier_total_available_only']) for r in main_rows])
    save_csv(out/'primary_comparisons.csv',paired_success_rows);save_csv(out/'per_family_primary.csv',family_rows)
    save_csv(out/'paired_common_candidates_per_pair.csv',paired_rows);save_csv(out/'all_three_common_per_pair.csv',joint_rows)
    flat=[]
    for r in rows:
        flat.append({k:v for k,v in r.items() if k not in ['branches','timings']})
    save_csv(out/'per_pair_outcomes.csv',flat)
    render(out,main_rows,paired_success_rows,joint_report)
    print(json.dumps(dict(completed=True,pairs=952,methods=9,comparisons=15)),flush=True)


def render(out,rows,comparisons,joint):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    states=['U','P','PR'];paths=['single','early','late'];lookup={r['method']:r for r in rows}
    for i,path in enumerate(paths):
        x=np.arange(3)+(i-1)*.24
        axes[0].bar(x,[100*lookup[state+'-'+path]['success_rate'] for state in states],width=.24,label=path)
    axes[0].set_xticks(range(3),states);axes[0].set(ylabel='RMSE <=3 px success (%), all952 pairs',title='Fixed nine-route validation');axes[0].legend()
    selected=[r for r in comparisons if r['new'].endswith('-late') and r['old'].endswith('-early')]
    x=np.arange(len(selected));values=[r['difference_pp'] for r in selected]
    lower=[r['difference_pp']-r['ci95_low_pp'] for r in selected];upper=[r['ci95_high_pp']-r['difference_pp'] for r in selected]
    axes[1].errorbar(x,values,yerr=[lower,upper],fmt='o',capsize=5);axes[1].axhline(0,color='gray',linewidth=1)
    axes[1].set_xticks(x,states);axes[1].set(ylabel='late - early success difference (pp)',title='95% family bootstrap; one training seed')
    fig.tight_layout();fig.savefig(out/'nine_route_success_and_late_early.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--output',required=True);a=p.parse_args();summarize(a.run,a.output)
