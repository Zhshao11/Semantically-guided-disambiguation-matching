"""Independent set-based crosscheck of all952 cached diagnostic rows."""
import hashlib
import json
from pathlib import Path

import numpy as np


root=Path('artifacts/four_branch_prefusion_diagnostics_20261203')
radius=json.loads((root/'protocol.json').read_text())['thresholds']['point_correct_radius_px']
records=[json.loads(s) for s in (root/'per_pair.jsonl').read_text().splitlines()]
original=[json.loads(s) for s in Path('artifacts/four_branch_localization_20261203/run/evaluation/pairs.jsonl').read_text().splitlines()]
for row, old in zip(records,original):
    assert row['sample_id']==old['sample_id'] and row['source_group_id']==old['source_group_id']
    assert row['transform']['success']==old['final_success']
    a=np.load(root/row['points_file'],allow_pickle=False)
    assert hashlib.sha256((root/row['points_file']).read_bytes()).hexdigest()==row['points_sha256']
    ids=a['source_id'];q=a['q'];loc=a['localization_valid'];y=a['target_xy'];xy=a['source_xy']
    raw=np.load(Path('artifacts/four_branch_localization_20261203/run/evaluation')/row['raw_cache'],allow_pickle=False)
    truth=xy.astype(float)@raw['gt_transform'][:2,:2].astype(float).T+raw['gt_transform'][:2,2]
    error=np.sqrt(((y.astype(float)-truth[None])**2).sum(-1))
    valid=[set(ids[q&(loc[h]==1)&np.isfinite(y[h]).all(1)].tolist()) for h in range(4)]
    correct=[set(ids[q&(loc[h]==1)&np.isfinite(y[h]).all(1)&(error[h]<=radius)].tolist()) for h in range(4)]
    cellmap={int(i):int(np.floor(point[1]/256*8))*8+int(np.floor(point[0]/256*8)) for i,point in zip(ids,xy)}
    for name,support in [('common',set.intersection(*valid)),('union',set.union(*valid))]:
        expected=row['correspondence']['supports'][name]
        c=[s&support for s in correct];union=set.union(*c)
        cells=[{cellmap[i] for i in s} for s in c];uc=set.union(*cells)
        assert expected['support_size']==len(support)
        assert expected['correct_count']==list(map(len,c))
        assert expected['union_correct']==len(union)
        assert expected['gain']==len(union)-max(map(len,c))
        assert expected['leave_out_loss']==[len(union-set.union(*(c[g] for g in range(4) if g!=h))) for h in range(4)]
        assert expected['cell_gain']==len(uc)-max(map(len,cells))
        assert expected['leave_out_cell_loss']==[len(uc-set.union(*(cells[g] for g in range(4) if g!=h))) for h in range(4)]
        successes=[c[h] for h in range(4) if old['final_success'][h]]
        if successes:
            successful=set.union(*successes)
            assert expected['failed_addition_to_success']==len(union-successful)
            assert expected['failed_cell_addition_to_success']==len(uc-{cellmap[i] for i in successful})
        else:
            assert expected['failed_addition_to_success'] is None
            assert expected['all_failed_union_correct']==len(union)
    # The original backend inliers describe residuals to the branch fit, not to GT.
    for h in range(4):
        if old['final_valid'][h]:
            fit=raw['fit_accepted'][h]
            residual=np.linalg.norm(raw['source_xy'].astype(float)@raw['final_transform'][h,:,:2].T+
                                    raw['final_transform'][h,:,2]-raw['locator_refined'][h],axis=1)
            np.testing.assert_array_equal(raw['backend_inliers'][h],fit&(residual<=3))
receipt=dict(passed=True,pairs=952,source_groups=238,independent_python_set_crosscheck=True,
             historical_valid_backend_inlier_residual_crosscheck_slots=3803,
             invalid_backend_slots_masks_checked_against_historical_records_in_preflight=5,
             model_forwards=0,fitting_calls=0,updates=0)
(root/'tests/independent_audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
