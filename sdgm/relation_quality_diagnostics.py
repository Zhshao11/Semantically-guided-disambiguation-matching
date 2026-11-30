"""Post-forward GT-only pool/quality/ranking attribution; no inference inputs."""
import torch


def ratio(numerator, denominator):
    return numerator/denominator if denominator else None


@torch.no_grad()
def quality_records(output, detail, threshold, generators):
    hv=output['hypothesis_valid']
    good=detail['geometric_supervision'] & detail['hypothesis_quality_target'].bool()
    passed=hv & (torch.sigmoid(output['hypothesis_quality_logits'])>=threshold)
    selected=output['selected_hypothesis']
    records=[]
    for i,generator in enumerate(generators):
        h=int(selected[i]);has_good=bool(good[i].any());has_pass=bool(passed[i].any())
        sv=output['diagnostics']['source_valid'][i]
        null=output['conditional_logits'][i,:,h].argmax(-1)==4 if h>=0 else torch.zeros_like(sv)
        records.append(dict(generator=generator,gt_control_supervised=bool(detail['control_supervised_samples'][i]),
            valid_hypotheses=int(hv[i].sum()),pool_has_good=has_good,at_least_one_quality_pass=has_pass,
            retained_at_least_one_good=bool((good[i]&passed[i]).any()),selected_good=bool(good[i,h]) if h>=0 else False,
            selected_hypothesis=h,no_hypothesis=not bool(hv[i].any()),
            all_quality_failed=bool(hv[i].any()) and not has_pass,
            null_queries=int((null&sv).sum()) if h>=0 else 0,
            null_eligible_queries=int(sv.sum()) if h>=0 else 0,
            selected_queries=int(output['selected_valid'][i].sum())))
    return records


def summarize_quality(records):
    result={}
    for generator in sorted({r['generator'] for r in records}):
        rows=[r for r in records if r['generator']==generator]
        supervised=[r for r in rows if r['gt_control_supervised']]
        matrix=[[0,0],[0,0]] # rows: good / no good; columns: pass / no pass
        for r in supervised:matrix[0 if r['pool_has_good'] else 1][0 if r['at_least_one_quality_pass'] else 1]+=1
        good=[r for r in supervised if r['pool_has_good']]
        kept=sum(r['retained_at_least_one_good'] for r in good);selected=sum(r['selected_good'] for r in good)
        result[generator]=dict(sample_presentations=len(rows),gt_control_supervised=len(supervised),
            matrix_rows=['pool_has_le3px','pool_has_no_le3px'],matrix_columns=['any_quality_pass','all_quality_fail'],matrix=matrix,
            good_pool_samples=len(good),retained_good_samples=kept,retained_good_given_good_pool=ratio(kept,len(good)),
            selected_good_samples=selected,selected_good_given_good_pool=ratio(selected,len(good)),
            no_hypothesis_samples=sum(r['no_hypothesis'] for r in rows),
            all_quality_failed_samples=sum(r['all_quality_failed'] for r in rows),
            point_null_queries=sum(r['null_queries'] for r in rows),
            point_null_eligible_queries=sum(r['null_eligible_queries'] for r in rows))
    return result


@torch.no_grad()
def offline_quality_detail(output, gt_affine, control_xy, control_valid, quality_rmse_px):
    """Only geometric GT targets; valid even for hard-gated heuristic scores.

    Evaluation must not require training set-loss to be defined for every
    baseline. This uses the same pixel-space probe RMSE and masks as the
    training quality label, without reading candidate/conditional scores.
    """
    gt=gt_affine.detach()[...,:2,:]
    points=control_xy.detach()
    truth=torch.einsum('bij,bmj->bmi',gt[...,:2],points)+gt[...,2][:,None]
    matrix=output['hypothesis_affine'].detach()
    prediction=torch.einsum('bhij,bmj->bhmi',matrix[...,:2],points)+matrix[...,2][:,:,None]
    squared=(prediction-truth[:,None]).square().sum(-1)
    error=(torch.where(control_valid[:,None],squared,torch.zeros_like(squared)).sum(-1)/control_valid.sum(-1).clamp_min(1)[:,None]).sqrt()
    keep=output['hypothesis_valid'] & control_valid.any(-1)[:,None]
    return dict(geometric_supervision=keep,hypothesis_quality_target=(error<=quality_rmse_px).to(error.dtype),
                control_supervised_samples=control_valid.any(-1),hypothesis_rmse_px=error)
