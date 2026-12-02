"""Fixed-denominator intervention analysis and predeclared cached readout probes."""
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path

import numpy as np

from sdgm.io import save_json, save_csv
from sdgm.locator_validation_metrics import distribution, paired_family_difference
from sdgm.raw_lineage import sha256_file


def transition(old, new, mask):
    old = old & mask; new = new & mask
    return dict(denominator=int(mask.sum()), old_hits=int(old.sum()), new_hits=int(new.sum()),
        retained=int((old & new).sum()), lost=int((old & ~new).sum()),
        added=int((~old & new).sum()), unchanged_miss=int((mask & ~old & ~new).sum()))


def vector_metrics(actual, centroid, eps):
    am = np.linalg.norm(actual, axis=-1); cm = np.linalg.norm(centroid, axis=-1)
    nonzero = (am > eps) & (cm > eps)
    cos = (actual[nonzero] * centroid[nonzero]).sum(-1) / (am[nonzero] * cm[nonzero])
    has_center = cm > eps
    projection = (actual[has_center] * centroid[has_center]).sum(-1) / cm[has_center]
    ratio = am[has_center] / cm[has_center]
    corr = None
    if len(am) > 1 and am.std() > eps and cm.std() > eps:
        corr = float(np.corrcoef(am, cm)[0, 1])
    return dict(count=len(am), actual_magnitude_px=distribution(am),
        flat_centroid_magnitude_px=distribution(cm), vector_difference_px=distribution(np.linalg.norm(actual-centroid,axis=-1)),
        actual_mean_xy_px=actual.mean(0).tolist() if len(actual) else None,
        flat_centroid_mean_xy_px=centroid.mean(0).tolist() if len(centroid) else None,
        both_nonzero_count=int(nonzero.sum()), undefined_direction_count=int((~nonzero).sum()),
        cosine_direction=distribution(cos), same_halfplane_count=int((cos>0).sum()),
        opposite_halfplane_count=int((cos<0).sum()), zero_dot_count=int((cos==0).sum()),
        actual_projection_on_centroid_px=distribution(projection), actual_to_centroid_magnitude_ratio=distribution(ratio),
        magnitude_pearson_r=corr, numeric_zero_epsilon_px=eps)


def summarize(config_path, run_dir, output):
    cfg=json.loads(Path(config_path).read_text());root=Path(run_dir);out=Path(output)
    if out.exists():raise FileExistsError('New summary directory required')
    complete=json.loads((root/'completion.json').read_text())
    if complete['pairs']!=952 or complete['phase']!='full952':raise ValueError('Requires all952 pairs')
    if json.loads((root/'locked_protocol.json').read_text())['config'] != cfg:
        raise ValueError('Run/summary configuration identity differs')
    rows=json.loads((root/'per_pair.json').read_text())
    baseline=[r for r in rows if r['intervention']=='only128'];new=[r for r in rows if r['intervention']=='incomplete128_zero']
    prior=[r for r in json.loads((Path(cfg['prior_stage_root'])/'per_pair.json').read_text()) if r['intervention']=='coarse_passthrough']
    for name,sha in cfg['prior_sha256'].items():
        if sha256_file(Path(cfg['prior_stage_root'])/name)!=sha:raise ValueError('Prior result changed: '+name)
    identities={r['sample_id']:r['family_id'] for r in baseline}
    names=['coarse','only128','incomplete128_zero'];groups=['all','complete','incomplete'];thresholds=cfg['thresholds_px']
    counts={g:{str(t):defaultdict(int) for t in thresholds} for g in groups}
    changes={g:{c:{str(t):defaultdict(int) for t in thresholds} for c in ['coarse_to_only128','only128_to_fallback','coarse_to_fallback']} for g in groups}
    source_changes={g:{str(t):defaultdict(int) for t in thresholds} for g in groups}
    all_geo=Counter();evaluation_denominators=Counter();validity=Counter();sample_hist=np.zeros(82,dtype=np.int64)
    errors={g:{n:[] for n in names} for g in groups};deltas={g:[] for g in groups}
    # Spatial maps retain fixed base slots; hits are binned by source and GT target.
    spatial={side:{g:{'denominator':np.zeros((4,4),int),'sample_count_sum':np.zeros((4,4),int),
        **{n:{str(t):np.zeros((4,4),int) for t in thresholds} for n in names}} for g in groups} for side in ['source','gt_target']}
    mechanism={g:defaultdict(list) for g in ['complete','incomplete']};mech_denominator=Counter()
    paired_rows=[];max_readout=0.;mirrors=defaultdict(list)
    for rec in json.loads((root/'pair_state_files.json').read_text()):
        path=root/rec['path']
        if sha256_file(path)!=rec['sha256']:raise ValueError('Run artifact content changed')
        with np.load(path,allow_pickle=False) as z:a={k:z[k] for k in z.files}
        geo=a['candidate_valid']&a['source_valid'][:,None];base=geo&a['gt_valid'][:,None]
        inc=a['incomplete128'];sample=a['response128_valid_sample_count'];masks=dict(all=base,complete=base&~inc,incomplete=base&inc)
        xy=dict(coarse=a['candidate_xy_coarse'],only128=a['normal_xy128'],incomplete128_zero=a['fallback_xy128'])
        valid=dict(coarse=geo,only128=a['normal_valid128'],incomplete128_zero=a['fallback_valid128'])
        err={n:np.linalg.norm(v.astype(float)-a['gt_xy'][:,None].astype(float),axis=-1) for n,v in xy.items()}
        evaluation_denominators['sources']+=int(a['gt_valid'].sum());evaluation_denominators['slots']+=int(base.sum())
        for g,m in [('all',geo),('complete',geo&~inc),('incomplete',geo&inc)]:all_geo[g]+=int(m.sum())
        sample_hist+=np.bincount(sample[geo].astype(int),minlength=82)
        validity['normal_valid']+=int((base&valid['only128']).sum());validity['fallback_valid']+=int((base&valid['incomplete128_zero']).sum())
        validity['restored']+=int((base&~valid['only128']&valid['incomplete128_zero']).sum())
        validity['lost']+=int((base&valid['only128']&~valid['incomplete128_zero']).sum())
        validity['all_geometric_restored']+=int((geo&~valid['only128']&valid['incomplete128_zero']).sum())
        validity['all_geometric_lost']+=int((geo&valid['only128']&~valid['incomplete128_zero']).sum())
        for g,mask in masks.items():
            common=mask&valid['only128']&valid['incomplete128_zero']
            deltas[g].append(err['incomplete128_zero'][common]-err['only128'][common])
            for n in names:errors[g][n].append(err[n][mask&valid[n]])
            for t in thresholds:
                hits={n:mask&valid[n]&(err[n]<=t) for n in names};v=counts[g][str(t)]
                v['slots']+=int(mask.sum());v['sources_with_group_slot']+=int(mask.any(-1).sum())
                v['fixed_all_sources']+=int(a['gt_valid'].sum())
                for n in names:v[n+'_hits']+=int(hits[n].sum());v[n+'_source_hits']+=int(hits[n].any(-1).sum())
                for n in names:v[n+'_valid']+=int((mask&valid[n]).sum())
                for key,o,n in [('coarse_to_only128','coarse','only128'),('only128_to_fallback','only128','incomplete128_zero'),('coarse_to_fallback','coarse','incomplete128_zero')]:
                    tr=transition(hits[o],hits[n],mask)
                    tr['added_due_restored_validity']=int((mask&~valid[o]&hits[n]).sum())
                    tr['added_with_previously_valid_coordinate']=int((mask&valid[o]&~hits[o]&hits[n]).sum())
                    for k,val in tr.items():changes[g][key][str(t)][k]+=val
                st=transition(hits['only128'].any(-1),hits['incomplete128_zero'].any(-1),a['gt_valid'])
                for k,val in st.items():source_changes[g][str(t)][k]+=val
                paired_rows.append(dict(pair_index=rec['pair_index'],sample_id=rec['sample_id'],family_id=identities[rec['sample_id']],group=g,threshold_px=t,
                    **transition(hits['only128'],hits['incomplete128_zero'],mask),
                    source_old_hits=int(hits['only128'].any(-1).sum()),source_new_hits=int(hits['incomplete128_zero'].any(-1).sum()),
                    source_denominator=int(a['gt_valid'].sum())))
            for side,coords in [('source',a['source_xy']),('gt_target',a['gt_xy'])]:
                ix=np.broadcast_to(np.floor(coords[:,0,None]/64).astype(int).clip(0,3),mask.shape)
                iy=np.broadcast_to(np.floor(coords[:,1,None]/64).astype(int).clip(0,3),mask.shape)
                s=spatial[side][g];np.add.at(s['denominator'],(iy[mask],ix[mask]),1)
                np.add.at(s['sample_count_sum'],(iy[mask],ix[mask]),sample[mask])
                for n in names:
                    for t in thresholds:
                        hit=mask&valid[n]&(err[n]<=t);np.add.at(s[n][str(t)],(iy[hit],ix[hit]),1)
        # No GT filter for mechanism: every original geometric slot contributes.
        max_readout=max(max_readout,float(a['readout_check_max_error']))
        for g,mask in [('complete',geo&~inc),('incomplete',geo&inc)]:
            mech_denominator[g]+=int(mask.sum());available=mask&a['probe_available']
            mech_denominator[g+'_available']+=int(available.sum())
            mechanism[g]['actual'].append(a['normal_actual_delta128'][available]);mechanism[g]['centroid'].append(a['probe_flat_centroid_delta'][available])
            mechanism[g]['applied'].append(a['normal_delta128'][available])
        mask=geo&~inc
        for k in ['actual_readout_delta','left_delta','right_delta']:mirrors[k].append(a['probe_'+k][mask])
    cat=lambda v:np.concatenate(v) if v else np.zeros((0,2))
    mech={g:dict(all_original_slots=mech_denominator[g],available=mech_denominator[g+'_available'],
        no_valid_samples=mech_denominator[g]-mech_denominator[g+'_available'],
        pre_output_mask=vector_metrics(cat(v['actual']),cat(v['centroid']),cfg['numeric_vector_epsilon_px']),
        applied_output=vector_metrics(cat(v['applied']),cat(v['centroid']),cfg['numeric_vector_epsilon_px'])) for g,v in mechanism.items()}
    original=cat(mirrors['actual_readout_delta']);left=cat(mirrors['left_delta']);right=cat(mirrors['right_delta'])
    ld=left-original;rd=right-original;eps=cfg['numeric_vector_epsilon_px']
    mirror=dict(count=len(original),population='every original geometric81-valid window; same cached cosine logits and temperature; noGT',
        left_shift_x_px=distribution(ld[:,0]),right_shift_x_px=distribution(rd[:,0]),
        left_readout_x_px=distribution(left[:,0]),right_readout_x_px=distribution(right[:,0]),
        right_minus_left_x_px=distribution((right-left)[:,0]),
        left_shift_toward_kept_side=int((ld[:,0]<-eps).sum()),right_shift_toward_kept_side=int((rd[:,0]>eps).sum()),
        left_xy_change_px=distribution(np.linalg.norm(ld,axis=-1)),right_xy_change_px=distribution(np.linalg.norm(rd,axis=-1)),
        left_mean_delta_xy=left.mean(0).tolist(),right_mean_delta_xy=right.mean(0).tolist(),
        interpretation='controlled cached-distribution perturbation; does not establish real boundary performance')
    pairing=paired_family_difference(baseline,new,cfg['bootstrap']['seed'],cfg['bootstrap']['replicates'])
    pairing_coarse=paired_family_difference(prior,new,cfg['bootstrap']['seed'],cfg['bootstrap']['replicates'])
    registration=[]
    for n,rr in [('coarse',prior),('only128',baseline),('incomplete128_zero',new)]:
        registration.append(dict(intervention=n,pairs=len(rr),successes=sum(r['success_le3px'] for r in rr),
            rate=sum(r['success_le3px'] for r in rr)/len(rr),failure_stage=dict(Counter(r['failure_stage'] for r in rr)),
            fit_eligible=sum(r['fit_eligible_count'] for r in rr),backend_calls=sum(r['backend_calls'] for r in rr)))
    def serial(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,dict):return {k:serial(x) for k,x in v.items()}
        return v
    result=dict(completed=True,denominators=dict(evaluation_denominators),all_geometric_groups=dict(all_geo),
        group_metrics=serial(counts),slot_transitions=serial(changes),source_transitions=serial(source_changes),
        validity=dict(validity),valid_sample_count_histogram=sample_hist.tolist(),registration=registration,
        registration_pairing=pairing,secondary_comparison_to_coarse=pairing_coarse,
        expected_pairs_and_families=dict(pairs=len(baseline),families=len(set(r['family_id'] for r in baseline))),
        errors={g:{n:distribution(np.concatenate(v)) for n,v in d.items()} for g,d in errors.items()},
        same_slot_delta={g:distribution(np.concatenate(v)) for g,v in deltas.items()},
        spatial4x4=serial(spatial),mechanism=mech,mirror_occlusion=mirror,
        independent_cached_readout_max_error_px=max_readout,bootstrap=cfg['bootstrap'],
        population_note='evaluation: same fixed GT-supported initial slots and source denominator; mechanism: ALL original geometric slots, noGT filter; group source populations overlap',
        optimizer_updates=0,training=False,no256_requery=True,OS_final_test=False,UBCv2=False,
        inference_does_not_use_GT=True,intervention_does_not_isolate_cause_of_missing_support=True)
    out.mkdir(parents=True);save_json(out/'summary.json',result);save_csv(out/'per_pair_local.csv',paired_rows)
    save_json(out/'per_pair_registration.json',rows);save_csv(out/'family_paired_success.csv',pairing['family_rows'])
    save_csv(out/'per_pair_registration.csv',[{k:r[k] for k in ['sample_id','family_id','intervention','success_le3px','rmse_px','final_valid','failure_stage','fit_eligible_count','robust_inlier_count']} for r in rows])
    render(out,spatial)
    print(json.dumps(dict(registration=registration,pairing={k:v for k,v in pairing.items() if k not in ['added_sample_ids','lost_sample_ids','family_rows']},mechanism=mech,mirror=mirror),ensure_ascii=False),flush=True)


def render(out,spatial):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for row,side in enumerate(['source','gt_target']):
        v=spatial[side]['all'];den=v['denominator']
        for col,name in enumerate(['coarse','only128','incomplete128_zero']):
            hit=v[name]['3.0'];rate=np.divide(hit,den,out=np.zeros_like(hit,dtype=float),where=den>0)*100
            im=axes[row,col].imshow(rate,vmin=0,vmax=10,cmap='Blues')
            for y in range(4):
                for x in range(4):axes[row,col].text(x,y,f'{hit[y,x]}/{den[y,x]}\n{rate[y,x]:.2f}%',ha='center',va='center',fontsize=7)
            axes[row,col].set(title=name+' '+side,xlabel='original x bin',ylabel='original y bin')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Fixed initial candidate slots <=3px (%)')
    fig.savefig(out/'spatial3px_before_after.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    maxden=max(spatial[side][g]['denominator'].max() for side in ['source','gt_target'] for g in ['complete','incomplete'])
    for row,side in enumerate(['source','gt_target']):
        for col,g in enumerate(['complete','incomplete']):
            den=spatial[side][g]['denominator'];im=axes[row,col].imshow(den,cmap='Oranges',vmin=0,vmax=maxden)
            for y in range(4):
                for x in range(4):axes[row,col].text(x,y,str(den[y,x]),ha='center',va='center',fontsize=8)
            axes[row,col].set(title=g+' fixed slots by '+side,xlabel='original x bin',ylabel='original y bin')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Candidate count (each panel printed exact counts)')
    fig.savefig(out/'support_group_distribution.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/incomplete128_diagnostic.json');p.add_argument('--run-dir',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();summarize(a.config,a.run_dir,a.output)
