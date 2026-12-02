"""Offline fixed-denominator results for a single predeclared readout probe."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np

from sdgm.io import save_json,save_csv
from sdgm.locator_validation_metrics import paired_family_difference
from sdgm.raw_lineage import sha256_file
from scripts.summarize_incomplete_window import transition


def dist(v):
    x=np.asarray(v,dtype=float).reshape(-1)
    if not np.isfinite(x).all():raise ValueError('Unmasked nonfinite statistic')
    if not len(x):return dict(count=0,mean=None,min=None,p01=None,p25=None,median=None,p75=None,p95=None,p99=None,max=None)
    p=np.percentile(x,[1,25,50,75,95,99])
    return dict(count=len(x),mean=float(x.mean()),min=float(x.min()),p01=float(p[0]),p25=float(p[1]),median=float(p[2]),
        p75=float(p[3]),p95=float(p[4]),p99=float(p[5]),max=float(x.max()))


def summarize(config_path,run_dir,output):
    cfg=json.loads(Path(config_path).read_text());root=Path(run_dir);out=Path(output)
    if out.exists():raise FileExistsError('New summary directory required')
    done=json.loads((root/'completion.json').read_text())
    if done['pairs']!=952 or done['phase']!='full952':raise ValueError('Full952 only')
    if json.loads((root/'locked_protocol.json').read_text())!=cfg:raise ValueError('Run/summary configuration differs')
    out.mkdir(parents=True);(out/'per_slot_metrics').mkdir()
    rows=json.loads((root/'per_pair.json').read_text());names=cfg['readouts'];by={k:[r for r in rows if r['intervention']==k] for k in names}
    group_names=['all','complete','incomplete'];thresholds=cfg['thresholds_px'];comparisons=[('decentered_vs_original','original','decentered'),('decentered_vs_zero','zero','decentered'),('zero_vs_original','original','zero')]
    coverage={g:{str(t):defaultdict(int) for t in thresholds} for g in group_names}
    changes={g:{c:{str(t):defaultdict(int) for t in thresholds} for c,_,_ in comparisons} for g in group_names}
    source_changes={g:{c:{str(t):defaultdict(int) for t in thresholds} for c,_,_ in comparisons} for g in group_names}
    error={g:{n:[] for n in names} for g in group_names};error_delta={g:{c:[] for c,_,_ in comparisons} for g in group_names}
    improvement={g:{c:Counter() for c,_,_ in comparisons} for g in group_names}
    fields=['delta_minus_centroid_norm_px','total_variation_uniform','l2_probability_uniform','kl_probability_uniform','entropy_nats','max_probability','raw_correlation_span','actual_logit_span','probability_mass_error','decomposition_error_px','delta_reconstruction_error_px']
    stats=defaultdict(lambda:defaultdict(list));den=Counter();geometry=Counter();nonzero=Counter();perpair=[];metric_files=[]
    spatial={n:{side:dict(total=np.zeros((4,4),int),hit3=np.zeros((4,4),int)) for side in ['source','gt_target']} for n in names}
    for f in json.loads((root/'pair_state_files.json').read_text()):
        path=root/f['path']
        if sha256_file(path)!=f['sha256']:raise ValueError('Per-slot probe results changed')
        with np.load(path,allow_pickle=False) as z:a={k:z[k] for k in z.files}
        geo=a['candidate_valid']&a['source_valid'][:,None];base=geo&a['gt_valid'][:,None];inc=a['incomplete128'];valid=a['normal_valid128']
        mask=dict(all=base,complete=base&~inc,incomplete=base&inc)
        xy=dict(original=a['normal_xy128'],zero=a['fallback_xy128'],decentered=a['corrected_xy128'])
        err={n:np.linalg.norm(v.astype(float)-a['gt_xy'][:,None].astype(float),axis=-1) for n,v in xy.items()}
        slot_values=dict(sample_id=a['sample_id'],family_id=a['family_id'],candidate_id=a['candidate_id'],
            fixed_initial_denominator=base,unchanged_valid=valid,incomplete128=inc,
            source_xy=a['source_xy'],gt_xy=a['gt_xy'],
            **{'error_'+n+'_px':v for n,v in err.items()},
            **{'stat_'+field:a['stat_'+field] for field in fields})
        metric_path=out/'per_slot_metrics'/f"{f['pair_index']:04d}.npz"
        np.savez_compressed(metric_path,**slot_values)
        metric_files.append(dict(pair_index=f['pair_index'],sample_id=str(a['sample_id']),
            path=str(metric_path.relative_to(out)),sha256=sha256_file(metric_path)))
        den['initial_slots']+=int(base.sum());den['fixed_sources']+=int(a['gt_valid'].sum());den['all_geometric_slots']+=int(geo.sum())
        for label,pop in [('all_geometric_complete',geo&~inc),('all_geometric_incomplete',geo&inc),('evaluation_complete',base&~inc),('evaluation_incomplete',base&inc)]:
            den[label]+=int(pop.sum());available=pop&a['stat_response_available']
            for field in fields:stats[label][field].append(a['stat_'+field][available])
        probe_good=base&valid&(err['decentered']<=3);zero_good=base&valid&(err['zero']<=3)
        for label,pop in [('incomplete_added3_vs_zero',base&inc&probe_good&~zero_good),('incomplete_lost3_vs_zero',base&inc&zero_good&~probe_good),
                          ('incomplete_retained3_vs_zero',base&inc&zero_good&probe_good)]:
            available=pop&a['stat_response_available'];den[label]+=int(pop.sum())
            for field in fields:stats[label][field].append(a['stat_'+field][available])
        for g,m in mask.items():
            usable=m&valid
            for n in names:error[g][n].append(err[n][usable])
            for c,old,new in comparisons:
                diff=err[new][usable]-err[old][usable];error_delta[g][c].append(diff);v=improvement[g][c]
                v['common_valid']+=int(usable.sum());v['improved']+=int((diff < -cfg['error_change_epsilon_px']).sum())
                v['worsened']+=int((diff > cfg['error_change_epsilon_px']).sum());v['unchanged']+=int((np.abs(diff)<=cfg['error_change_epsilon_px']).sum())
            for t in thresholds:
                hit={n:m&valid&(err[n]<=t) for n in names};d=coverage[g][str(t)]
                d['fixed_slots']+=int(m.sum());d['fixed_sources']+=int(a['gt_valid'].sum());d['sources_with_group_slot']+=int(m.any(-1).sum())
                d['unchanged_valid_slots']+=int(usable.sum());d['invalid_uncovered_slots']+=int((m&~valid).sum())
                for n in names:d[n+'_hits']+=int(hit[n].sum());d[n+'_source_hits']+=int(hit[n].any(-1).sum())
                for c,old,new in comparisons:
                    tr=transition(hit[old],hit[new],m)
                    for k,v in tr.items():changes[g][c][str(t)][k]+=v
                    st=transition(hit[old].any(-1),hit[new].any(-1),a['gt_valid'])
                    for k,v in st.items():source_changes[g][c][str(t)][k]+=v
                    perpair.append(dict(pair_index=f['pair_index'],sample_id=str(a['sample_id']),family_id=str(a['family_id']),group=g,threshold_px=t,comparison=c,**tr,
                        source_retained=st['retained'],source_lost=st['lost'],source_added=st['added'],source_denominator=st['denominator']))
        for group,pop in [('all',geo),('incomplete',geo&inc),('complete',geo&~inc),('evaluation_incomplete',base&inc)]:
            geometry[group+'_outside_support_hull']+=int((pop&a['probe_outside_support_hull']).sum())
            geometry[group+'_outside_native_image']+=int((pop&a['probe_outside_native_image']).sum())
            geometry[group+'_slots']+=int(pop.sum())
        mag=a['stat_delta_minus_centroid_norm_px'];nz=base&inc&valid&(mag>cfg['error_change_epsilon_px'])
        nonzero['incomplete_nonzero_slots']+=int(nz.sum())
        nonzero['improved_vs_zero']+=int((nz&(err['decentered']<err['zero']-cfg['error_change_epsilon_px'])).sum())
        nonzero['worsened_vs_zero']+=int((nz&(err['decentered']>err['zero']+cfg['error_change_epsilon_px'])).sum())
        for n in names:
            hits=base&valid&(err[n]<=3)
            for side,coordinates in [('source',a['source_xy']),('gt_target',a['gt_xy'])]:
                ix=np.broadcast_to(np.floor(coordinates[:,0,None]/64).astype(int).clip(0,3),base.shape)
                iy=np.broadcast_to(np.floor(coordinates[:,1,None]/64).astype(int).clip(0,3),base.shape)
                np.add.at(spatial[n][side]['total'],(iy[base],ix[base]),1)
                np.add.at(spatial[n][side]['hit3'],(iy[hits],ix[hits]),1)
    cat=lambda v:np.concatenate(v) if v else np.empty(0)
    summarized_stats={g:{field:dist(cat(v)) for field,v in values.items()} for g,values in stats.items()}
    summarized_errors={g:{n:dist(cat(v)) for n,v in values.items()} for g,values in error.items()}
    summarized_delta={g:{c:dict(**dict(improvement[g][c]),distribution=dist(cat(v))) for c,v in values.items()} for g,values in error_delta.items()}
    pairing={c:paired_family_difference(by[o],by[n],cfg['bootstrap']['seed'],cfg['bootstrap']['replicates']) for c,o,n in comparisons}
    registration=[dict(intervention=n,pairs=len(rr),successes=sum(r['success_le3px'] for r in rr),rate=sum(r['success_le3px'] for r in rr)/len(rr),
        failure_stage=dict(Counter(r['failure_stage'] for r in rr)),fit_eligible=sum(r['fit_eligible_count'] for r in rr),backend_calls=sum(r['backend_calls'] for r in rr)) for n,rr in by.items()]
    values={r['intervention']:r['successes'] for r in registration}
    interpretation=('better_than_zero_with_nonzero_correction_gain' if values['decentered']>values['zero'] and nonzero['improved_vs_zero']>0 else
        'better_than_original_but_not_zero' if values['decentered']>values['original'] and values['decentered']<=values['zero'] else 'no_improvement')
    # A positive point estimate is not established superiority. Keep the
    # predeclared directional bucket, but qualify it using the ALREADY fixed
    # family interval and candidate net coverage rather than inventing a fix.
    zero_pairing=pairing['decentered_vs_zero']
    candidate_net3=changes['all']['decentered_vs_zero']['3.0']['new_hits']-changes['all']['decentered_vs_zero']['3.0']['old_hits']
    superiority_supported=(zero_pairing['interval95_pp'][0]>0 and candidate_net3>0)
    interpretation_text=cfg['interpretation'][interpretation]
    if interpretation=='better_than_zero_with_nonzero_correction_gain' and not superiority_supported:
        interpretation_text=('Point estimate above zero baseline, but reliable extra correction is NOT established: '
            'inspect the predeclared family interval and candidate net coverage; no formal fix or new module claim.')
    def serial(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,dict):return {k:serial(x) for k,x in v.items()}
        return v
    summary=dict(completed=True,pairs=952,denominators=dict(den),group_coverage=serial(coverage),slot_transitions=serial(changes),source_transitions=serial(source_changes),
        same_slot_errors=summarized_errors,same_slot_error_changes=summarized_delta,per_slot_stat_distributions=summarized_stats,
        geometry_diagnostics=dict(geometry),nonzero_response_correction=dict(nonzero),registration=registration,family_pairing=pairing,
        spatial4x4=serial(spatial),predeclared_point_estimate_bucket=interpretation,interpretation_text=interpretation_text,
        superiority_over_zero_supported_by_fixed_interval_and_net3=bool(superiority_supported),
        interval_and_candidate_coverage_qualification=dict(family_interval95_pp=zero_pairing['interval95_pp'],candidate_net3=candidate_net3),
        note='mechanism probe only;not a formal fix;95% intervals conditional on fixed single model/sample families,not repeated training seeds',
        contracts=done,optimizer_updates=0,feature_queries=0,stage256_queries=0,OS_final_test=False,UBCv2=False)
    save_json(out/'summary.json',summary);save_csv(out/'per_pair_local.csv',perpair)
    save_json(out/'per_slot_metric_files.json',metric_files)
    save_csv(out/'per_pair_registration.csv',[{k:r[k] for k in ['sample_id','family_id','intervention','success_le3px','rmse_px','final_valid','failure_stage','fit_eligible_count','robust_inlier_count']} for r in rows])
    for c,p in pairing.items():save_csv(out/(c+'_family.csv'),p['family_rows'])
    render(out,spatial,summarized_stats)
    print(json.dumps(dict(registration=registration,interpretation=interpretation,pairing={c:{k:v for k,v in p.items() if k not in ['family_rows','added_sample_ids','lost_sample_ids']} for c,p in pairing.items()},stats=summarized_stats['all_geometric_incomplete']),ensure_ascii=False),flush=True)


def render(out,spatial,stats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['original','zero','decentered'];fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for row,side in enumerate(['source','gt_target']):
        for col,n in enumerate(names):
            den=spatial[n][side]['total'];hit=spatial[n][side]['hit3'];rate=np.divide(hit,den,out=np.zeros_like(hit,dtype=float),where=den>0)*100
            im=axes[row,col].imshow(rate,vmin=0,vmax=10,cmap='Blues')
            for y in range(4):
                for x in range(4):axes[row,col].text(x,y,f'{hit[y,x]}/{den[y,x]}\n{rate[y,x]:.2f}%',ha='center',va='center',fontsize=7)
            axes[row,col].set(title=n+' '+side,xlabel='original x bin',ylabel='original y bin')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Fixed initial candidate slots <=3px (%)')
    fig.savefig(out/'fixed_response_spatial3px.png',dpi=170);plt.close(fig)
    keys=['delta_minus_centroid_norm_px','total_variation_uniform','raw_correlation_span','actual_logit_span']
    fig,axes=plt.subplots(1,4,figsize=(14,4),layout='constrained')
    for ax,k in zip(axes,keys):
        v=stats['all_geometric_incomplete'][k];qs=[v[p] for p in ['p01','p25','median','p75','p95','p99']]
        ax.plot([1,25,50,75,95,99],qs,marker='o');ax.set(title=k,xlabel='Per-slot percentile',ylabel='value');ax.grid(alpha=.2)
    fig.savefig(out/'incomplete_response_quantiles.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/support_centroid_probe.json');p.add_argument('--run-dir',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();summarize(a.config,a.run_dir,a.output)
