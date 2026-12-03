"""Frozen five-output FHReg scoring; original backend and official FSC separate."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from sdgm.fhreg_metric_recalculation import aggregate,cleaned,control_error,score


ROOT=Path('artifacts/fhreg_branch_metrics_20261203')
OFFICIAL=Path('/Users/shihao/Documents/ChatGPT/轻量化/implementation/runs/sar_references_v1/GUSO')
RULES=Path('/Users/shihao/Documents/ChatGPT/轻量化/outputs/FHReg评价口径重算/评价规则.md')
FOUR=Path('artifacts/four_branch_localization_20261203/run/evaluation')
SINGLE=Path('artifacts/cardinality_1x1_20261203/run/evaluation')
MODELS=['branch1','branch2','branch3','branch4','independent1x1']
FSC=None;CLEAN=None;P=None;FOUR_ROWS=None;SINGLE_ROWS=None


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def setup(protocol):
    global P,FSC,CLEAN,FOUR_ROWS,SINGLE_ROWS
    P=protocol
    spec=importlib.util.spec_from_file_location('published_fhreg_fsc',OFFICIAL/'utils/fsc.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);FSC=module.FSC
    tree=ast.parse((OFFICIAL/'utils/rs_metrics.py').read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='compute_rmse_and_inliers')
    namespace={'np':np};exec(compile(ast.Module(body=[function],type_ignores=[]),'official_metric.py','exec'),namespace)
    CLEAN=namespace['compute_rmse_and_inliers']
    FOUR_ROWS=read_rows(FOUR/'pairs.jsonl');SINGLE_ROWS=read_rows(SINGLE/'development_5000.jsonl')


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'logs').mkdir(exist_ok=True);(ROOT/'tests').mkdir(exist_ok=True)
    if (ROOT/'protocol.json').exists():raise FileExistsError('protocol already locked')
    four=read_rows(FOUR/'pairs.jsonl');single=read_rows(SINGLE/'development_5000.jsonl')
    assert len(four)==len(single)==952 and len({r['source_group_id'] for r in four})==238
    files={};identities=[]
    for a,b in zip(four,single):
        for key in ['sample_id','source_group_id','domain_fingerprint']:assert a[key]==b[key],(key,a['sample_id'])
        identities.append(dict(sample_id=a['sample_id'],source_group_id=a['source_group_id']))
        for directory,row in [(FOUR,a),(SINGLE,b)]:
            p=directory/row['diagnostic_arrays'];files[str(p)]=sha(p);assert files[str(p)]==row['arrays_sha256']
    for p in [FOUR/'pairs.jsonl',SINGLE/'development_5000.jsonl',RULES,OFFICIAL/'utils/fsc.py',OFFICIAL/'utils/rs_metrics.py',OFFICIAL/'zero_shot_msaw_os.py']:
        files[str(p)]=sha(p)
    expected={'utils/fsc.py':'034fe60cb132659019611b994aeb72f91c380ecd341b81ba1b1ec0baae90152b',
              'utils/rs_metrics.py':'19813801a2d052d4654bbbd461aef8c9b7d341b701d38ed9343dd2cbb26cde5b',
              'zero_shot_msaw_os.py':'367c5789c7ac4daad3038bec454ef7bd3c248e70d00fb0601cdf630678f7b8d0'}
    for name,digest in expected.items():assert sha(OFFICIAL/name)==digest
    assert subprocess.check_output(['git','-C',str(OFFICIAL),'rev-parse','HEAD'],text=True).strip()=='f3e5420d59902edd025f06159b9a2b2320ea51d4'
    import scipy,sys,platform
    p=dict(task='FHReg metric recalculation for frozen four branches and independently trained1x1',
        base_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        models=MODELS,stages=['original_backend','official_FSC_affine3'],pairs=952,source_groups=238,
        identities=identities,input_sha256=files,
        checkpoint_identity_sources=['artifacts/four_branch_localization_20261203/run/evaluate_initial_receipt.json',
                                     'artifacts/cardinality_1x1_20261203/run/initialization_receipt.json'],
        input_definition='I: all actual64->128 localization-valid correspondences before own quality/geometric eligibility filtering; one original source query per row; no GT/Q trimming',
        original_output='O: historical backend_inliers only when historical final_valid=true; on failed fit, O empty even if diagnostic inlier mask has true entries',
        official_output='run unmodified FSC(I_source,I_target,affine,3,Point); own2000 proposals and per-call numpy seed0; replaces original quality/geometric filter+robust fit, separately labeled',
        no_coarse_projection_as_matches=True,coordinates='original256 pixel centers, optical source->SAR target, xy; homogeneous GT divide by last coordinate',
        point_correct='strict error<3; paper no extra dedup, code GT-correct target np.unique',
        paper='NCM=sum correct/M; recall=sum correct/sum initial count; precision=sum correct/sum output count; RMSE=sqrt(sum min(error,5)^2/sum output count)',
        paper_SR='not uniquely specified by original paper; labeled clipped-correspondence RMSE<5 with output>=3 and valid postprocess, plus untruncated supplement',
        code='GT-clean<3,target dedup;>=3 clean matches required; per-pair RMSE otherwise5; macro mean RMSE,NCM,precision,recall; recall denominator initial GT-correct,target-dedup count',
        independent_controls='retain archived17x17 valid controls; original<=3 successes exact regression; supplemental strict<3,<5 from matrices; do not replace with FHReg other experiment16x16 probes',
        failure='all952 retained; short FSC return, nonfinite matrix/coordinates, <3 points or numerical exception yields empty output and code RMSE5; no GT fallback',
        workers=4,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,
        no_training=True,no_network_forward=True,no_test=True,no_fusion=True,no_selector=True,
        expected_original_success=[407,572,542,496,517],expected_original_valid=[952,951,951,949,939],
        environment=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
                         additional_dependency='/tmp/fhreg_branch_metrics_dependencies_20261203; isolated scipy1.16.3; repository venv unchanged'))
    for name in p['checkpoint_identity_sources']:p['input_sha256'][name]=sha(name)
    write(ROOT/'protocol.json',p);print('locked952 matched pairs,1904 historical arrays,5 fixed outputs')


def task(index):
    arow,brow=FOUR_ROWS[index],SINGLE_ROWS[index]
    a_path=FOUR/arow['diagnostic_arrays'];b_path=SINGLE/brow['diagnostic_arrays']
    assert sha(a_path)==P['input_sha256'][str(a_path)] and sha(b_path)==P['input_sha256'][str(b_path)]
    with np.load(a_path,allow_pickle=False) as archive:a={k:archive[k] for k in archive.files}
    with np.load(b_path,allow_pickle=False) as archive:b={k:archive[k] for k in archive.files}
    np.testing.assert_array_equal(a['source_xy'],b['source_xy'])
    source=a['source_xy'].astype(float);gt=a['gt_transform'].astype(float)
    rows=[];arrays={};parity=0
    for h,model in enumerate(MODELS):
        if h<4:
            target=a['locator_refined'][h].astype(float);valid=a['locator_valid'][h]
            eligible=a['fit_accepted'][h];inliers=a['backend_inliers'][h]
            old_ok=arow['final_valid'][h];old_matrix=arow['final_transform'][h];old_error=arow['final_error'][h]
            failure=arow['failure_reason'][h] if not old_ok else None
        else:
            target=b['local_refined'].astype(float);valid=b['local_valid']
            eligible=b['fit_accepted'];inliers=b['backend_inliers']
            old_ok=brow['final_valid'];old_matrix=brow['final_transform'];old_error=brow['final_error']
            failure=brow['fit_status'] if not old_ok else None
        assert not (eligible&~valid).any() and not (inliers&~eligible).any()
        assert np.isfinite(source[valid]).all() and np.isfinite(target[valid]).all()
        raw_source,raw_target=source[valid],target[valid]
        output_mask=inliers if old_ok else np.zeros(len(source),bool)
        stages=[('original_backend',source[output_mask],target[output_mask],old_matrix,old_ok,failure)]
        reason=None;ok=False;matrix=None;fsource=np.empty((0,2));ftarget=np.empty((0,2))
        if len(raw_source)<3:reason='initial_matches_less_than3'
        else:
            try:
                fitted=FSC(raw_source,raw_target,'affine',3,'Point')
                if len(fitted)!=4:reason='official_FSC_short_failure_return'
                else:
                    matrix,_,fsource,ftarget=fitted
                    ok=(matrix is not None and np.asarray(matrix).shape==(3,3) and np.isfinite(matrix).all()
                        and len(fsource)>=3 and fsource.shape==ftarget.shape and np.isfinite(fsource).all() and np.isfinite(ftarget).all())
                    if not ok:reason='invalid_FSC_matrix_or_output'
            except (ValueError,np.linalg.LinAlgError,FloatingPointError,IndexError,ZeroDivisionError) as exc:
                reason=type(exc).__name__+':'+str(exc)
        if not ok:matrix=None;fsource=np.empty((0,2));ftarget=np.empty((0,2))
        stages.append(('official_FSC_affine3',fsource,ftarget,matrix,ok,reason))
        initial_published=CLEAN(gt,raw_source,raw_target,5);initial=cleaned(raw_source,raw_target,gt)
        np.testing.assert_allclose(initial_published[0],initial['rmse'],atol=1e-12,rtol=1e-12)
        assert len(initial_published[1])==initial['count'];parity+=1
        for stage,out_source,out_target,matrix,ok,reason in stages:
            metrics=score(raw_source,raw_target,out_source,out_target,gt,ok)
            published=CLEAN(gt,out_source,out_target,5)
            np.testing.assert_allclose(published[0],metrics['released_RMSE_px'],atol=1e-12,rtol=1e-12)
            assert len(published[1])==metrics['released_NCM'];parity+=1
            assert metrics['released_SR3']==(metrics['released_NCM']>=3)
            rmse=control_error(matrix,ok,a['control_xy'].astype(float),a['control_valid'],gt)
            if stage=='original_backend':
                assert (rmse is None)==(old_error is None)
                if rmse is not None:np.testing.assert_allclose(rmse,old_error,atol=1e-9,rtol=1e-9)
            rows.append(dict(index=index,sample_id=arow['sample_id'],source_group_id=arow['source_group_id'],
                model=model,stage=stage,**metrics,control_RMSE_px=rmse,
                control_SR3_strict=rmse is not None and rmse<3,control_SR5_strict=rmse is not None and rmse<5,
                original_protocol_success_le3=rmse is not None and rmse<=3,
                transform=None if not ok else np.asarray(matrix).tolist(),failure_reason=reason,
                original_failed_diagnostic_inlier_count=int(inliers.sum()) if not old_ok else None,
                coordinate_file=f'coordinates/{index:04d}.npz'))
            arrays[model+'_'+stage+'_source']=out_source;arrays[model+'_'+stage+'_target']=out_target
        arrays[model+'_initial_source']=raw_source;arrays[model+'_initial_target']=raw_target
    path=ROOT/'coordinates'/f'{index:04d}.npz';np.savez_compressed(path,**arrays)
    return rows,dict(index=index,sha256=sha(path),official_function_parity_calls=parity)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if args.prepare:prepare();return
    p=json.loads((ROOT/'protocol.json').read_text())
    for path,digest in p['input_sha256'].items():assert sha(path)==digest,path
    if (ROOT/'summary.json').exists():raise FileExistsError('completed evaluation must not be overwritten')
    (ROOT/'coordinates').mkdir(exist_ok=True)
    execution=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),protocol_sha256=sha(ROOT/'protocol.json'),
                   sources={name:sha(name) for name in ['sdgm/fhreg_metric_recalculation.py','scripts/recompute_fhreg_branch_metrics.py']})
    write(ROOT/'execution.json',execution);start=time.monotonic();rows=[];manifest=[]
    with ProcessPoolExecutor(max_workers=4,initializer=setup,initargs=(p,)) as pool:
        for packet,receipt in pool.map(task,range(952),chunksize=1):
            rows.extend(packet);manifest.append(receipt)
            if len(manifest)%25==0:print(json.dumps(dict(pairs=len(manifest),total=952,seconds=round(time.monotonic()-start,2))),flush=True)
    summaries=[]
    for model in MODELS:
        for stage in p['stages']:
            selected=[r for r in rows if r['model']==model and r['stage']==stage];assert len(selected)==952
            summary=aggregate(selected)
            summary.update(model=model,stage=stage,control_SR3_strict_count=sum(r['control_SR3_strict'] for r in selected),
                control_SR5_strict_count=sum(r['control_SR5_strict'] for r in selected),
                control_SR3_strict_percent=100*np.mean([r['control_SR3_strict'] for r in selected]),
                control_SR5_strict_percent=100*np.mean([r['control_SR5_strict'] for r in selected]),
                control_success_le3_count=sum(r['original_protocol_success_le3'] for r in selected),
                failure_reasons=dict(Counter(r['failure_reason'] for r in selected if not r['postprocess_valid'])))
            if stage=='original_backend':
                h=MODELS.index(model)
                assert summary['control_success_le3_count']==p['expected_original_success'][h]
                assert 952-summary['postprocess_failures']==p['expected_original_valid'][h]
            summaries.append(summary)
    with (ROOT/'per_pair.jsonl').open('w') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n')
    with (ROOT/'summary.csv').open('w',newline='') as f:
        fields=list(summaries[0]);writer=csv.DictWriter(f,fields,lineterminator='\n');writer.writeheader()
        writer.writerows([{k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,dict) else v for k,v in r.items()} for r in summaries])
    write(ROOT/'summary.json',summaries);write(ROOT/'coordinate_manifest.json',manifest)
    write(ROOT/'completion.json',dict(status='complete_and_stopped',pairs=952,source_groups=238,models=5,rows=len(rows),
        official_FSC_calls=4760,official_metric_parity_calls=sum(r['official_function_parity_calls'] for r in manifest),
        no_training=True,optimizer_updates=0,model_forward_calls=0,no_sealed_test=True,
        all_input_files_still_match=all(sha(path)==digest for path,digest in p['input_sha256'].items()),
        wall_seconds=time.monotonic()-start,execution=execution))
    print(json.dumps(summaries,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
