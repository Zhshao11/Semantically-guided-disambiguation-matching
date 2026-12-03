"""Independent verification from saved FHReg outputs, without new fitting."""
import hashlib
import json
from pathlib import Path

import numpy as np


root=Path('artifacts/fhreg_branch_metrics_20261203')
p=json.loads((root/'protocol.json').read_text())
rows=[json.loads(s) for s in (root/'per_pair.jsonl').read_text().splitlines()]
summaries=json.loads((root/'summary.json').read_text())
original=Path('artifacts/four_branch_localization_20261203/run/evaluation')
source_rows=[json.loads(s) for s in (original/'pairs.jsonl').read_text().splitlines()]
points=[]
for i in range(952):
    historical=np.load(original/source_rows[i]['diagnostic_arrays'],allow_pickle=False)
    points.append(historical['gt_transform'].astype(float))
for r in rows:
    a=np.load(root/r['coordinate_file'],allow_pickle=False)
    model,stage=r['model'],r['stage'];gt=points[r['index']]
    x=a[model+'_'+stage+'_source'];y=a[model+'_'+stage+'_target']
    initial_x=a[model+'_initial_source'];initial_y=a[model+'_initial_target']
    mapped=gt@np.c_[x,np.ones(len(x))].T
    e=np.sqrt(np.sum((mapped[:2].T/mapped[2,:,None]-y)**2,1))
    assert r['initial_count']==len(initial_x) and r['output_count']==len(x)
    assert r['correct_lt3']==int(np.count_nonzero(e<3))
    assert np.isclose(r['clipped_squared_error_sum'],sum(min(float(v),5.)**2 for v in e),rtol=1e-12,atol=1e-10)
    unique_correct=np.unique(y[e<3],axis=0)
    assert r['released_NCM']==len(unique_correct)
    assert r['released_SR3']==(len(unique_correct)>=3)
    assert r['released_RMSE_px']==5. if len(unique_correct)<3 else r['released_RMSE_px']<3
    assert r['sample_id']==p['identities'][r['index']]['sample_id']
    assert r['source_group_id']==p['identities'][r['index']]['source_group_id']
for s in summaries:
    subset=[r for r in rows if r['model']==s['model'] and r['stage']==s['stage']]
    assert len(subset)==952
    initial=sum(r['initial_count'] for r in subset);output=sum(r['output_count'] for r in subset)
    correct=sum(r['correct_lt3'] for r in subset)
    assert s['initial_matches']==initial and s['output_matches']==output and s['correct_matches_lt3']==correct
    np.testing.assert_allclose(s['paper_NCM'],correct/952)
    np.testing.assert_allclose(s['paper_recall_percent'],100*correct/initial)
    np.testing.assert_allclose(s['paper_precision_percent'],100*correct/output)
    np.testing.assert_allclose(s['paper_RMSE_clipped_pooled_px'],np.sqrt(sum(r['clipped_squared_error_sum'] for r in subset)/output))
    for key,field in [('released_SR3_percent','released_SR3'),('released_precision_macro_percent','released_precision'),('released_recall_macro_percent','released_recall')]:
        np.testing.assert_allclose(s[key],100*sum(r[field] for r in subset)/952)
    np.testing.assert_allclose(s['released_RMSE_mean_px'],sum(r['released_RMSE_px'] for r in subset)/952)
for file,digest in p['input_sha256'].items():assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest
for item in json.loads((root/'coordinate_manifest.json').read_text()):
    assert hashlib.sha256((root/'coordinates'/f"{item['index']:04d}.npz").read_bytes()).hexdigest()==item['sha256']
receipt=dict(passed=True,pairs=952,groups=238,models=5,stages=2,scored_rows=len(rows),
             independent_integer_and_formula_aggregation=True,all_input_and_saved_coordinate_hashes_valid=True,
             additional_FSC_calls=0,model_forward_calls=0,optimizer_updates=0)
(root/'tests/independent_audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
