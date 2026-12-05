"""Read-only epoch02 trace analysis. Never loads weights, images, models or solvers.

All candidate labels retain the saved <=2px diagnostic boundary. Only existing
internal matrices are projected onto the frozen public probes; final metrics and
RANSAC masks are read verbatim, never recomputed or selected again.
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from sdgm.module_evaluation import mask_at
from sdgm.os8044_reference.geomcore.evaluation import fixed_synthetic_probes

HASHING = False

def guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        name = str(args[0]).lower()
        if name.endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')) or (name.endswith(('.pt', '.pth', '.ckpt')) and not HASHING):
            raise PermissionError('No images or weight deserialization in offline analysis')
    if event == 'import' and args[0].split('.')[0] in {'torch', 'rasterio', 'PIL'}:
        raise PermissionError('No model/image runtime imports')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    global HASHING
    h = hashlib.sha256()
    HASHING = True
    try:
        with Path(path).open('rb') as f:
            for block in iter(lambda: f.read(1024*1024), b''):
                h.update(block)
    finally:
        HASHING = False
    return h.hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def save_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in r.items()})


def stats(values):
    a = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    return dict(N=len(a), min=float(a.min()) if len(a) else None,
                median=float(np.median(a)) if len(a) else None,
                mean=float(a.mean()) if len(a) else None,
                P90=float(np.quantile(a, .9)) if len(a) else None,
                max=float(a.max()) if len(a) else None)


def point_error(point, truth):
    p = np.asarray(point, float)
    return float(np.linalg.norm(p-truth)) if p.shape == (2,) and np.isfinite(p).all() else None


def spatial(points):
    a = np.asarray(points, float).reshape(-1, 2)
    a = a[np.isfinite(a).all(-1)]
    if not len(a):
        return dict(N=0, bbox_area_fraction=None, rank=None, occupied_16x16_cells=0,
                    centroid=None, span=None, min_image_margin=None)
    span = np.ptp(a, axis=0)
    return dict(N=len(a), bbox_area_fraction=float(np.prod(span)/(255.**2)),
                rank=int(np.linalg.matrix_rank(a-a.mean(0))),
                occupied_16x16_cells=len(np.unique(np.clip(np.floor(a/16), 0, 15), axis=0)),
                centroid=a.mean(0).tolist(), span=span.tolist(),
                min_image_margin=float(np.min(np.minimum(a, 255-a))))


def geometry_probes(reference):
    a = np.asarray(reference, float)
    support = cv2.warpAffine(np.ones((256, 256), np.float32), a, (256, 256),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > .999
    source, target = fixed_synthetic_probes(a, optical_mask=np.ones((256, 256), bool), sar_aug_mask=support)
    return a, support, source, target


def candidate_facts(source, reference):
    truth = np.asarray(source['source_xy']) @ reference[:, :2].T+reference[:, 2]
    result = []
    for c in source['candidates']:
        re, ae = point_error(c['raw_xy'], truth), point_error(c['active_xy'], truth)
        result.append(dict(candidate_id=c['candidate_id'], raw_error_px=re, active_error_px=ae,
                           raw_correct=bool(c['raw_valid'] and re is not None and re <= 2.),
                           active_correct=bool(c['active_valid'] and ae is not None and ae <= 2.),
                           move_px=point_error(c['active_xy'], np.asarray(c['raw_xy'], float))))
    return truth, result


def b1_candidates(source, reference):
    """Compare every valid nonwinner against the original candidate-or-null winner."""
    truth, facts = candidate_facts(source, reference)
    stage = source['stages']['before_correction']
    winner = stage['option_slot']
    candidates = source['candidates']
    win_score = stage['null_score'] if winner is None else candidates[winner]['before_score']
    win_delta = 0. if winner is None else candidates[winner]['correction_delta']
    win_support = None if winner is None else candidates[winner].get('support')
    result = []
    for slot, (c, fact) in enumerate(zip(candidates, facts)):
        if not c['active_valid'] or slot == winner:
            continue
        gap = win_score-c['before_score']
        gain = c['correction_delta']-win_delta
        options_after = [x['after_score'] for j, x in enumerate(candidates) if j != slot and x['active_valid']]
        options_after.append(source['stages']['after_correction']['null_score'])
        deficit_after = max(options_after)-c['after_score']
        promoted = source['stages']['after_correction']['option_slot'] == slot
        # No tolerance creates an artificial scientific effect: expose raw floats.
        if gain <= 0:
            category = 'no_positive_relative_score_gain'
        elif promoted:
            category = 'positive_gain_promoted'
        else:
            category = 'positive_gain_insufficient_for_top_option'
        competing = [x for j, x in enumerate(candidates) if j != slot and x['active_valid']]
        best_other = max(competing, key=lambda x: x['before_score']) if competing else None
        result.append(dict(source_id=source['source_id'], candidate_id=c['candidate_id'], input_slot=slot,
            correct_nonwinner=fact['active_correct'], active_error_px=fact['active_error_px'],
            before_winner_slot=winner, before_winner_id=stage['option_id'], competitor_is_null=winner is None,
            score_gap_before=gap, candidate_delta=c['correction_delta'], before_winner_delta=win_delta,
            relative_score_gain=gain, deficit_vs_original_winner_after=gap-gain,
            deficit_vs_best_other_after=deficit_after, promoted=promoted,
            before_rank=c['before_rank'], after_rank=c['after_rank'], category=category,
            candidate_support=c.get('support'), winner_support=win_support,
            relative_support=None if win_support is None else c['support']-win_support,
            best_other_candidate_id=None if best_other is None else best_other['candidate_id'],
            gap_vs_best_other_candidate=None if best_other is None else best_other['before_score']-c['before_score'],
            relative_gain_vs_best_other_candidate=None if best_other is None else c['correction_delta']-best_other['correction_delta'],
            relative_support_vs_best_other_candidate=None if best_other is None else c['support']-best_other['support'],
            candidate_delta_vs_null=c['correction_delta'],
            candidate_gap_vs_null=stage['null_score']-c['before_score'],
            support_usable=c.get('support_usable'), valid_neighbor_count=c.get('valid_neighbor_count'),
            raw_support_causal_effect='unknown; head also reads learned node features'))
    return result


def pair_summary(trace_record, row, ref):
    t = trace_record['trace'];a, support, probes, targets = geometry_probes(ref)
    assert len(probes) == row['num_evaluation_points']
    result = dict(pair_id=t['pair_id'], parent_group=row['parent_group'],
                  final_rmse_px=row['registration_rmse'], SR5=row['SR5'],
                  valid_output=row['evaluation_success'], filtered_correspondences=row['matches'],
                  terminal_inliers=row['inliers'], final_failure=row['failure_detail'],
                  native_selection_status=t['native_selection_status'])
    for stage in ['first_soft', 'final_soft', 'hard_selected']:
        g=t['internal_geometry'][stage]
        m=np.asarray(g['matrix'], float)
        value=float(np.sqrt(np.mean(np.sum((probes@m[:, :2].T+m[:, 2]-targets)**2, axis=-1)))) if g['valid'] else None
        result[stage+'_rmse_px']=value
        result[stage+'_valid']=g['valid']
    result['native_soft_hard_gap_px']=t['internal_geometry']['soft_hard_gap']['rmse_px']
    result.update(trace_record['offline_diagnostic']['counts'])
    rec=t['records']
    result['model_selected_sources']=sum(s['model_selected_slot'] is not None for s in rec)
    result['native_eligible_correspondences']=sum(s['final_correspondence']['eligible'] for s in rec)
    assert sum(s['final_correspondence'].get('common_filter_kept',False) for s in rec)==row['matches']
    assert sum(s['final_correspondence'].get('common_ransac_inlier',False) for s in rec)==row['inliers']
    return result


def b3_chain(tr, row, reference):
    t=tr['trace'];a, support, _, _=geometry_probes(reference)
    groups={k:[] for k in ['raw_pool','active_pool','selected','native_eligible','common_filtered','terminal_inliers']}
    counters=Counter();source_rows=[];candidate_rows=[];moves=[];selected_moves=[]
    for s in t['records']:
        truth,facts=candidate_facts(s,a);cs=s['candidates'];f=s['final_correspondence'];slot=s['model_selected_slot']
        raw=[c for c in cs if c['raw_valid']];active=[c for c in cs if c['active_valid']]
        selected=slot is not None;eligible=f['eligible'];filtered=f.get('common_filter_kept',False);inlier=f.get('common_ransac_inlier',False)
        assert not inlier or filtered
        assert not filtered or eligible
        assert not eligible or selected
        stages=dict(raw_pool=bool(raw),active_pool=bool(active),selected=selected,native_eligible=eligible,
                    common_filtered=filtered,terminal_inliers=inlier)
        raw_good=any(x['raw_correct'] for x in facts);active_good=any(x['active_correct'] for x in facts)
        correct=dict(raw_pool=raw_good,active_pool=active_good,
                     selected=bool(selected and facts[slot]['active_correct']))
        fe=point_error(f.get('target_xy'),truth) if f['present'] else None
        for k in ['native_eligible','common_filtered','terminal_inliers']:
            correct[k]=bool(stages[k] and fe is not None and fe<=2.)
        for k,present in stages.items():
            counters[k+'_sources']+=present;counters[k+'_correct_sources']+=correct[k]
            if present:groups[k].append(s)
        counters['raw_candidates']+=len(raw);counters['active_candidates']+=len(active)
        counters['review_invalidated_candidates']+=sum(c['raw_valid'] and not c['active_valid'] for c in cs)
        qfail=selected and 'quality_pass_false' in f['failure_reasons']
        counters['selected_quality_fail']+=qfail
        counters['selected_native_rejected_quality_pass']+=selected and not eligible and not qfail
        if not raw:first='no_raw_candidates'
        elif not active:first='review_no_active_candidates'
        elif not selected:first='model_reject_or_invalid'
        elif not eligible:first='native_quality_failure' if qfail else 'native_rejection_quality_pass; final_iterative_gate_unknown'
        elif not filtered:first='common_filter'
        elif not inlier:first='public_ransac_outlier'
        else:first='terminal_inlier'
        counters['source_first_loss__'+first]+=1
        common_reasons=[]
        if eligible:
            src=np.asarray(f['source_xy'],float);tgt=np.asarray(f['target_xy'],float);score=f['score']
            if not np.isfinite(src).all() or not np.isfinite(tgt).all() or score is None or not np.isfinite(score):
                common_reasons.append('nonfinite')
            else:
                if not ((src>=0)&(src<=255)).all():common_reasons.append('source_outside')
                if not ((tgt>=0)&(tgt<=255)).all():common_reasons.append('target_outside')
                if score<0:common_reasons.append('negative_score')
                if not mask_at(src[None],np.ones((256,256),bool))[0]:common_reasons.append('source_support')
                if not mask_at(tgt[None],support)[0]:common_reasons.append('target_support')
            assert filtered == (not common_reasons)
        source_rows.append(dict(pair_id=t['pair_id'],source_id=s['source_id'],source_xy=s['source_xy'],
            raw_valid_candidates=len(raw),active_valid_candidates=len(active),raw_correct_ids=[x['candidate_id'] for x in facts if x['raw_correct']],
            active_correct_ids=[x['candidate_id'] for x in facts if x['active_correct']],selected_slot=slot,selected_id=s['model_selected_id'],
            selected_active_xy=None if slot is None else cs[slot]['active_xy'],
            selected_raw_xy=None if slot is None else cs[slot]['raw_xy'],
            final_target_xy=f.get('target_xy'),final_score=f.get('score'),endpoint_error_px=fe,
            first_observed_loss=first,reasons=f['failure_reasons'],common_filter_failure_reasons=common_reasons,**stages))
        for c,fact in zip(cs,facts):
            if c['raw_valid'] and c['active_valid']:
                moves.append(fact['move_px'])
            if selected and c['input_slot']==slot:selected_moves.append(fact['move_px'])
            if fact['raw_correct'] and not c['active_valid']:counters['raw_correct_eligibility_lost']+=1
            if fact['raw_correct'] and c['active_valid'] and not fact['active_correct']:counters['raw_correct_moved_wrong']+=1
            if not fact['raw_correct'] and fact['active_correct']:counters['new_correct_after_review']+=1
            candidate_rows.append(dict(pair_id=t['pair_id'],source_id=s['source_id'],source_xy=s['source_xy'],
                input_slot=c['input_slot'],raw_xy=c['raw_xy'],active_xy=c['active_xy'],
                raw_valid=c['raw_valid'],active_valid=c['active_valid'],**fact,
                review_failure_reasons=c['review_failure_reasons'],locator_probability=c.get('locator_probability'),
                selected=bool(selected and slot==c['input_slot'])))
    assert counters['common_filtered_sources']==row['matches'] and counters['terminal_inliers_sources']==row['inliers']
    summary=dict(pair_id=t['pair_id'],parent_group=row['parent_group'],failure=row['failure_detail'],
                 final_rmse_px=row['registration_rmse'],**dict(counters))
    for stage, sources in groups.items():
        summary[stage+'_source_spatial']=spatial([s['source_xy'] for s in sources])
        if stage in ['raw_pool','active_pool']:
            key='raw_xy' if stage=='raw_pool' else 'active_xy';valid='raw_valid' if stage=='raw_pool' else 'active_valid'
            points=[c[key] for s in sources for c in s['candidates'] if c[valid]]
        else:points=[s['final_correspondence']['target_xy'] for s in sources]
        summary[stage+'_target_spatial']=spatial(points)
    summary['candidate_displacement_px']=stats(moves);summary['selected_displacement_px']=stats(selected_moves)
    summary['native_distance_gate_decomposition']='unknown: updated native iterative affine/masks not retained; no solver replay'
    return summary,source_rows,candidate_rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',required=True);p.add_argument('--frozen',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    root=Path(args.runs).resolve();frozen=Path(args.frozen).resolve();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('No overwrite of an existing delivery')
    # Hash files only. Checkpoints are never deserialized.
    index=read(frozen/'files.sha256.json');inputs={}
    for name,expected in index.items():
        assert sha(frozen/name)==expected,name
    inputs[str(frozen/'files.sha256.json')]=sha(frozen/'files.sha256.json')
    instances=read(frozen/'subsets/evaluation_instances.json')['instances']['module_val']
    refs={r['pair_id']:r for r in instances};ids=list(refs);assert len(ids)==176
    groups={r['pair_id']:r['parent_group'] for r in instances}
    lock=dict(schema='module_val_saved_trace_lock.v1',start_commit='63d45b002b37d61ca935f4315829eded2625f93a',
        training_execution_commit='ed9c435d10f4de80ffe219c1b9b46e128a36f8bf',
        methods={},permissions={k:False for k in ['training','optimizer','threshold_changes','checkpoint_reselection','model_forward','real_evaluation','module_test','timing']},
        source='existing selected epoch02 module_val records only',candidate_correctness='<=2px diagnostic; SR strict<5px unchanged')
    records={};pairs={};b1events=[];b1sources=[];b3sources=[];b3candidates=[];b3summaries=[];allstats={}
    remote={}
    remote_log=out/'zzvr_readonly_sha256.log'
    if remote_log.exists():
        remote={line.split(maxsplit=1)[1].strip():line.split()[0] for line in remote_log.read_text().splitlines()}
    for m in ['B0','B1','B2','B3']:
        r=root/m;selection=read(r/'selection.json');assert selection['best']['epoch']==2 and not selection['test_consumed']
        cp_hash=sha(r/'epoch02.pt');assert cp_hash==selection['selected_file_sha256']==sha(r/'best.pt')
        if remote:assert remote[f'runs/{m}/epoch02.pt']==cp_hash
        for name in ['epoch02.pt','best.pt','selection.json','locked_config.json','val_epoch02.jsonl','val_epoch02_traces.jsonl.gz','val_epoch02.summary.json']:
            inputs[str(r/name)]=sha(r/name)
        if remote:assert remote[f'runs/{m}/val_epoch02_traces.jsonl.gz']==inputs[str(r/'val_epoch02_traces.jsonl.gz')]
        lock['methods'][m]=dict(selected_epoch=2,checkpoint_sha256=cp_hash,model_digest=selection['best']['checkpoint_sha'],
            config_sha256=inputs[str(r/'locked_config.json')],trace_sha256=inputs[str(r/'val_epoch02_traces.jsonl.gz')])
    lock['input_sha256']=inputs;lock['remote_hashes_match_local']=bool(remote)
    write(out/'locked_inputs.json',lock)
    sys.addaudithook(guard)
    for m in ['B0','B1','B2','B3']:
        r=root/m;rows=[json.loads(s) for s in (r/'val_epoch02.jsonl').read_text().splitlines()]
        assert [x['pair_id'] for x in rows]==ids
        pairs[m]={};records[m]={};summaries=[]
        with gzip.open(r/'val_epoch02_traces.jsonl.gz','rt') as f:
            for line_number,(line,row) in enumerate(zip(f,rows),1):
                tr=json.loads(line);t=tr['trace'];pid=t['pair_id'];a=np.asarray(refs[pid]['A_forward'])
                assert pid==row['pair_id'] and row['checkpoint_model_digest']==lock['methods'][m]['model_digest']
                assert len(t['records'])==144 and len({x['source_id'] for x in t['records']})==144
                pair=pair_summary(tr,row,a);pair['saved_trace_line']=line_number
                records[m][pid]=tr;pairs[m][pid]=pair;summaries.append(pair)
                # Validate existing offline candidate labels and identities, no inference.
                for s,d in zip(t['records'],tr['offline_diagnostic']['sources']):
                    _,facts=candidate_facts(s,a)
                    assert d['source_id']==s['source_id']
                    assert d['raw_correct_ids']==[c['candidate_id'] for c in facts if c['raw_correct']]
                    assert d['active_correct_ids']==[c['candidate_id'] for c in facts if c['active_correct']]
                    if m=='B1':
                        ev=b1_candidates(s,a)
                        for e in ev:e.update(pair_id=pid,saved_trace_line=line_number)
                        b1events.extend(ev)
                        cs=[c for c in s['candidates'] if c['active_valid']]
                        bs=sorted([c['before_score'] for c in cs]+[s['stages']['before_correction']['null_score']],reverse=True)
                        delta=[c['correction_delta'] for c in cs]
                        b1sources.append(dict(pair_id=pid,source_id=s['source_id'],before_top1_top2_gap=bs[0]-bs[1] if len(bs)>1 else None,
                            candidate_delta_min=min(delta) if delta else None,candidate_delta_max=max(delta) if delta else None,
                            candidate_delta_spread=max(delta)-min(delta) if delta else None,
                            before_option=s['stages']['before_correction']['option_id'],after_option=s['stages']['after_correction']['option_id'],
                            promoted=s['new_winner_after_correction']))
                if m=='B3':
                    ch,sr,cr=b3_chain(tr,row,a);b3summaries.append(ch)
                    if not row['evaluation_success']:b3sources.extend(sr);b3candidates.extend(cr)
        assert len(pairs[m])==176
        save_csv(out/f'{m}_all176_pairs.csv',summaries)
        allstats[m]=dict(N=176,SR5_successes=sum(x['SR5'] for x in summaries),valid=sum(x['valid_output'] for x in summaries))
    changes=[];promotions=[]
    for pid in ids:
        b=pairs['B0'][pid];q=pairs['B2'][pid]
        if b['SR5']==q['SR5']:continue
        tr=records['B2'][pid];tr0=records['B0'][pid]
        same_pool=([(s['source_id'],[(c['candidate_id'],c['raw_xy'],c['raw_valid']) for c in s['candidates']]) for s in tr['trace']['records']]==[(s['source_id'],[(c['candidate_id'],c['raw_xy'],c['raw_valid']) for c in s['candidates']]) for s in tr0['trace']['records']])
        event=dict(pair_id=pid,change='gained' if q['SR5'] else 'lost',same_raw_candidate_pool=same_pool,
            causal_status='unknown; independently trained upstream/pools/locator; no same-model counterfactual')
        for tag,rec in [('B0',b),('B2',q)]:event.update({tag+'_'+k:v for k,v in rec.items() if k not in ['pair_id','parent_group']})
        event['parent_group']=q['parent_group'];changes.append(event)
        for s,d in zip(tr['trace']['records'],tr['offline_diagnostic']['sources']):
            if not d['nonwinner_becomes_winner']:continue
            before=s['stages']['before_correction']['option_slot'];after=s['stages']['after_correction']['option_slot'];c=s['candidates'][after];fc=s['final_correspondence']
            same_id=fc.get('candidate_id')==c['candidate_id']
            promotions.append(dict(pair_id=pid,change=event['change'],source_id=s['source_id'],source_xy=s['source_xy'],
                before_candidate_id=s['stages']['before_correction']['option_id'],promoted_candidate_id=c['candidate_id'],
                before_score=c['before_score'],delta=c['correction_delta'],after_score=c['after_score'],support=c.get('support'),
                promoted_existing_correct=d['promoted_existing_correct_identity'],feedback_cancels=d['feedback_cancels_correct_promotion'],
                final_candidate_id=fc.get('candidate_id'),same_identity_final=same_id,final_eligible=bool(same_id and fc['eligible']),
                promoted_raw_xy=c['raw_xy'],promoted_active_xy=c['active_xy'],
                final_target_xy=fc.get('target_xy'),final_score=fc.get('score'),
                final_failure_reasons=fc['failure_reasons'],saved_trace_line=q['saved_trace_line'],
                common_filtered=bool(same_id and fc.get('common_filter_kept')),terminal_inlier=bool(same_id and fc.get('common_ransac_inlier')),
                final_endpoint_correct2px=bool(same_id and d['final_eligible_endpoint_correct']),
                coordinate_lineage=fc.get('coordinate_lineage'),causal_status=event['causal_status']))
    assert Counter(x['change'] for x in changes)==dict(gained=16,lost=11)
    assert sum(x['promoted'] for x in b1sources)==0
    b1correct=[x for x in b1events if x['correct_nonwinner']]
    b1pair=[]
    for pid in ids:
        ce=[e for e in b1correct if e['pair_id']==pid];se=[s for s in b1sources if s['pair_id']==pid]
        b1pair.append(dict(pair_id=pid,correct_nonwinner_candidates=len(ce),
            no_positive_relative_score_gain=sum(x['relative_score_gain']<=0 for x in ce),
            positive_gain_insufficient=sum(x['relative_score_gain']>0 and not x['promoted'] for x in ce),
            correct_nonwinner_promotions=sum(x['promoted'] for x in ce),
            gap_before=stats([x['score_gap_before'] for x in ce]),relative_score_gain=stats([x['relative_score_gain'] for x in ce]),
            relative_support=stats([x['relative_support'] for x in ce]),
            all_sources_top1_top2_gap=stats([x['before_top1_top2_gap'] for x in se]),
            all_sources_delta_spread=stats([x['candidate_delta_spread'] for x in se])))
    failures=[r for r in b3summaries if r['final_rmse_px'] is None];assert len(failures)==41
    b3aggregate={k:sum(r.get(k,0) for r in failures) for k,v in failures[0].items() if isinstance(v,int)}
    summary=dict(scope='selected epoch02 existing module_val only; no new real inference/evaluation',methods=allstats,
        B2=dict(gained=16,lost=11,causal_status='unknown for all27',
            event_summary={kind:dict(pairs=sum(r['change']==kind for r in changes),
                promotion_events=sum(r['change']==kind for r in promotions),
                correct_promotion_events=sum(r['change']==kind and r['promoted_existing_correct'] for r in promotions),
                correct_promotion_terminal_inliers=sum(r['change']==kind and r['promoted_existing_correct'] and r['terminal_inlier'] for r in promotions)) for kind in ['gained','lost']}),
        B1=dict(source_queries=len(b1sources),all_nonwinner_candidates=len(b1events),correct_nonwinner_candidates=len(b1correct),
            correct_nonwinner_sources=len({(r['pair_id'],r['source_id']) for r in b1correct}),
            promotions=0,categories=dict(Counter(e['category'] for e in b1correct)),
            correct_nonwinner_gap_before=stats([x['score_gap_before'] for x in b1correct]),
            correct_nonwinner_relative_score_gain=stats([x['relative_score_gain'] for x in b1correct]),
            correct_nonwinner_relative_support=stats([x['relative_support'] for x in b1correct]),
            correct_nonwinner_support_strictly_greater=sum(x['relative_support'] is not None and x['relative_support']>0 for x in b1correct),
            correct_nonwinner_support_not_greater=sum(x['relative_support'] is not None and x['relative_support']<=0 for x in b1correct),
            correct_nonwinner_support_null_comparator=sum(x['relative_support'] is None for x in b1correct),
            correct_nonwinner_candidate_support_comparison=dict(
                positive=sum(x['relative_support_vs_best_other_candidate'] is not None and x['relative_support_vs_best_other_candidate']>0 for x in b1correct),
                nonpositive=sum(x['relative_support_vs_best_other_candidate'] is not None and x['relative_support_vs_best_other_candidate']<=0 for x in b1correct)),
            correct_nonwinner_relative_gain_vs_best_other_candidate=stats([x['relative_gain_vs_best_other_candidate'] for x in b1correct]),
            correct_nonwinner_delta_vs_null=stats([x['candidate_delta_vs_null'] for x in b1correct]),
            correct_nonwinner_rank_improved=sum(x['after_rank']<x['before_rank'] for x in b1correct),
            competitor_breakdown={kind:dict(N=sum(x['competitor_is_null']==is_null for x in b1correct),
                positive_relative_gain=sum(x['competitor_is_null']==is_null and x['relative_score_gain']>0 for x in b1correct))
                for kind,is_null in [('null',True),('candidate',False)]},
            all_source_gap=stats([x['before_top1_top2_gap'] for x in b1sources]),
            all_source_correction_spread=stats([x['candidate_delta_spread'] for x in b1sources]),
            support_vs_scoring_causality='unknown: learned correction reads node features plus support, no counterfactual head call'),
        B3=dict(failed_pairs=41,failure_counts=dict(Counter(r['failure'] for r in failures)),failed_pair_stage_totals=b3aggregate,
            failed_pairs_filtered_lt3=sum(r['common_filtered_sources']<3 for r in failures),
            failed_pairs_filtered_3to5=sum(3<=r['common_filtered_sources']<6 for r in failures),
            failed_pairs_filtered_ge6=sum(r['common_filtered_sources']>=6 for r in failures),
            failed_candidate_displacements_px=stats([r['move_px'] for r in b3candidates if r['raw_valid'] and r['active_valid']]),
            failed_selected_displacements_px=stats([r['move_px'] for r in b3candidates if r['selected']]),
            failed_review_error_improved=sum(r['active_error_px']<r['raw_error_px'] for r in b3candidates if r['raw_valid'] and r['active_valid']),
            failure_stage_spatial={stage:{'source_bbox_fraction':stats([r[stage+'_source_spatial']['bbox_area_fraction'] for r in failures]),
                'occupied_source_cells':stats([r[stage+'_source_spatial']['occupied_16x16_cells'] for r in failures])} for stage in ['active_pool','selected','native_eligible','common_filtered','terminal_inliers']},
            raw_correct_moved_wrong_all176=sum(r.get('raw_correct_moved_wrong',0) for r in b3summaries),
            new_correct_after_review_all176=sum(r.get('new_correct_after_review',0) for r in b3summaries)),
        gaps=['Native iterative selector updated affine/iteration masks not saved; quality-pass native rejection cannot be fully decomposed without replay.',
              'No per-stage model counterfactual: B2 vs B0 success attribution remains unknown; pools and all learned weights differ.',
              'Support-only causal effect not identified: B1 correction also uses learned node features.',
              'Final public matrix not retained in these traces; saved final RMSE/counts/inlier identities are retained and used verbatim.'],
        executed='only metadata hashing, saved trace arithmetic, saved internal-matrix projection; no RANSAC rerun, model construction, image reads, optimizer, new evaluation or test',
        remote_hashes_match_local=bool(remote))
    save_csv(out/'B2_vs_B0_27_changed_pairs.csv',changes);save_csv(out/'B2_27pairs_promotion_events.csv',promotions)
    save_csv(out/'B1_176_pair_score_audit.csv',b1pair);save_csv(out/'B1_correct_nonwinner_candidates.csv',b1correct)
    with gzip.open(out/'B1_all_source_score_gaps.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(b1sources[0]));w.writeheader();w.writerows(b1sources)
    save_csv(out/'B3_41_failure_chains.csv',failures);save_csv(out/'B3_41_failure_sources.csv',b3sources)
    with gzip.open(out/'B3_41_failure_candidate_coordinates.jsonl.gz','wt') as f:
        for row in b3candidates:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    write(out/'B3_all176_chains.json',b3summaries)
    # Check original byte identities again after read-only arithmetic.
    assert all(sha(Path(path))==expected for path,expected in inputs.items())
    write(out/'summary.json',summary)
    write(out/'read_only_audit.json',dict(passed=True,input_files_unchanged=True,
        weights_hashed_only=True,model_or_optimizer_constructed=False,real_images_opened=False,
        real_forward_or_evaluation=False,module_test=False,source_trace_order_complete=176,
        saved_common_masks_match_rows=True,saved_candidate_identity_correctness_recomputed=True,
        numpy_version=np.__version__,opencv_version=cv2.__version__))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
