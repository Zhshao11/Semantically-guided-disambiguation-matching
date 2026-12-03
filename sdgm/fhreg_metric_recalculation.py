"""FHReg paper equations and released scoring, kept explicitly separate."""
import numpy as np


def errors(source, target, matrix):
    source=np.asarray(source,np.float64).reshape(-1,2)
    target=np.asarray(target,np.float64).reshape(-1,2)
    if source.shape!=target.shape:raise ValueError('unpaired coordinates')
    matrix=np.asarray(matrix,np.float64)
    if matrix.shape==(2,3):matrix=np.vstack([matrix,[0,0,1]])
    if matrix.shape!=(3,3) or not np.isfinite(matrix).all():raise ValueError('invalid reference matrix')
    predicted=matrix@np.vstack([source.T,np.ones(len(source))])
    predicted=predicted[:2]/predicted[2:3]
    result=np.linalg.norm(predicted.T-target,axis=1)
    if not np.isfinite(result).all():raise ValueError('nonfinite reference error')
    return result


def cleaned(source,target,gt):
    source=np.asarray(source,np.float64).reshape(-1,2);target=np.asarray(target,np.float64).reshape(-1,2)
    keep=errors(source,target,gt)<3
    source,target=source[keep],target[keep]
    target,indices=np.unique(target,axis=0,return_index=True);source=source[indices]
    e=errors(source,target,gt)
    rmse=float(np.sqrt(np.mean(e**2))) if len(e)>=3 else 5.
    return dict(count=len(e),rmse=rmse,success=rmse<3,rmse_lt1=rmse<1)


def score(raw_source,raw_target,output_source,output_target,gt,ok):
    if not ok and len(output_source):raise ValueError('failed pipeline must not publish output matches')
    initial=cleaned(raw_source,raw_target,gt);final=cleaned(output_source,output_target,gt)
    e=errors(output_source,output_target,gt);n=len(e)
    squared=float(np.sum(np.minimum(e,5)**2))
    truncated=float(np.sqrt(squared/n)) if n else None
    full=float(np.sqrt(np.mean(e**2))) if n else None
    correct=int((e<3).sum())
    # No GT-dependent coordinates or transform are ever fed back to an estimator.
    return dict(initial_count=len(raw_source),output_count=n,correct_lt3=correct,
        initial_correct_unique_target=initial['count'],final_correct_unique_target=final['count'],
        clipped_squared_error_sum=squared,clipped_pair_correspondence_rmse=truncated,
        untruncated_pair_correspondence_rmse=full,
        paper_SR5_clipped_correspondence_assumption=bool(ok and n>=3 and truncated<5),
        SR5_untruncated_correspondence_supplement=bool(ok and n>=3 and full<5),
        released_RMSE_px=final['rmse'] if ok else 5.,released_SR3=bool(ok and final['success']),
        released_RMSE_lt1=bool(ok and final['rmse_lt1']),
        released_NCM=final['count'] if ok else 0,
        released_precision=final['count']/n if n and ok else 0.,
        released_recall=final['count']/initial['count'] if initial['count'] and ok else 0.,
        postprocess_valid=bool(ok))


def aggregate(rows):
    m=len(rows)
    if not m:raise ValueError('empty evaluation')
    initial=sum(r['initial_count'] for r in rows);output=sum(r['output_count'] for r in rows)
    correct=sum(r['correct_lt3'] for r in rows);squared=sum(r['clipped_squared_error_sum'] for r in rows)
    return dict(pairs=m,initial_matches=initial,output_matches=output,correct_matches_lt3=correct,
        empty_output_pairs=sum(r['output_count']==0 for r in rows),postprocess_failures=sum(not r['postprocess_valid'] for r in rows),
        paper_NCM=correct/m,paper_recall_percent=100*correct/initial if initial else None,
        paper_precision_percent=100*correct/output if output else None,
        paper_RMSE_clipped_pooled_px=float(np.sqrt(squared/output)) if output else None,
        paper_SR5_clipped_correspondence_assumption_count=sum(r['paper_SR5_clipped_correspondence_assumption'] for r in rows),
        paper_SR5_clipped_correspondence_assumption_percent=100*np.mean([r['paper_SR5_clipped_correspondence_assumption'] for r in rows]),
        SR5_untruncated_correspondence_supplement_percent=100*np.mean([r['SR5_untruncated_correspondence_supplement'] for r in rows]),
        released_SR3_count=sum(r['released_SR3'] for r in rows),released_SR3_percent=100*np.mean([r['released_SR3'] for r in rows]),
        released_RMSE_mean_px=float(np.mean([r['released_RMSE_px'] for r in rows])),
        released_NCM_mean=float(np.mean([r['released_NCM'] for r in rows])),
        released_precision_macro_percent=100*np.mean([r['released_precision'] for r in rows]),
        released_recall_macro_percent=100*np.mean([r['released_recall'] for r in rows]),
        released_RMSE_lt1_percent=100*np.mean([r['released_RMSE_lt1'] for r in rows]))


def control_error(matrix,ok,controls,valid,gt):
    if not ok:return None
    controls=np.asarray(controls)[valid]
    if not len(controls):return None
    if np.asarray(matrix).shape==(2,3):matrix=np.vstack([matrix,[0,0,1]])
    truth=np.asarray(gt)@np.vstack([controls.T,np.ones(len(controls))])
    prediction=np.asarray(matrix)@np.vstack([controls.T,np.ones(len(controls))])
    delta=truth[:2]/truth[2:3]-prediction[:2]/prediction[2:3]
    return float(np.sqrt(np.mean(np.sum(delta**2,axis=0))))
