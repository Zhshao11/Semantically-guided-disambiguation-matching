"""Recompute the requested columns from saved metadata/correspondences only."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sdgm.eight_metric_reporting import matching_record, summarize_matching, registration_columns


def recompute(directory):
    directory=Path(directory)
    expected=json.loads((directory/'expected_pair_ids.json').read_text())
    previous=[json.loads(s) for s in (directory/'matching_records.jsonl').read_text().splitlines()]
    if [r['pair_id'] for r in previous]!=expected:raise ValueError('Pair order/coverage differs')
    records=[]
    for i,pid in enumerate(expected):
        with np.load(directory/'correspondences'/f'{i:04d}.npz',allow_pickle=False) as z:
            if z['pair_id'].item()!=pid:raise ValueError('Wrong correspondence identity')
            records.append(matching_record(pid,z['initial_source'],z['initial_target'],z['initial_valid'],
                z['final_source'],z['final_target'],z['A_forward']))
    result=summarize_matching(records,expected)
    registered=json.loads((directory/'matching_summary.json').read_text())
    if result!=registered:raise ValueError('Independent correspondence summary differs')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--supplement-root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--tracks',nargs='+',default=['full','module'],help='Registered experiment IDs, e.g. B0 B1 B2 B3')
    args=p.parse_args();root=Path(args.supplement_root);out=Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    result={};table=[]
    for track in args.tracks:
        corr=root/'runs'/track/'correspondences';resource=root/'runs'/track/'resources'
        matches=recompute(corr)
        reg=json.loads((corr/'registration_summary.json').read_text())
        saved=[json.loads(s) for s in (corr/'matching_records.jsonl').read_text().splitlines()]
        independent=registration_columns([dict(pair_id=r['pair_id'],solved=r['replay_rmse_px'] is not None,rmse_px=r['replay_rmse_px']) for r in saved], [r['pair_id'] for r in saved])
        if reg!=independent:raise ValueError('Independent registration summary differs')
        resources=json.loads((resource/'parameter_inventory.json').read_text())
        flops=json.loads((resource/'FLOPs.json').read_text())
        speed=json.loads((resource/'timing_summary.json').read_text())
        values=[r['GFLOPs'] for r in flops['runs']]
        row=dict(experiment=track,SR_pct=reg['SR_pct'],NCM=matches['NCM3'],Recall_pct=matches['Recall3_pct'],
            Recall_defined_N=f"{matches['Recall_defined_pairs']}/{matches['N']}",
            Precision_pct=matches['Precision3_pct'],RMSE_pixel=reg['RMSE_pixel'],Params_M=resources['Params_M'],
            GFLOPs_supported_kernels_min=min(values),GFLOPs_supported_kernels_max=max(values),
            Speed_E2E_median_ms=speed['E2E_ms']['median'],Speed_E2E_P90_ms=speed['E2E_ms']['P90'],
            measured_E2E_pairs_per_second=speed['E2E_measured_pairs_per_second'],
            NCM5=matches['NCM5'],Precision5_pct=matches['Precision5_pct'])
        result[track]=dict(table_row=row,registration=reg,matching=matches,FLOPs=flops,speed=speed)
        table.append(row)
    (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    with (out/'main_table.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n');w.writeheader();w.writerows(table)
    print(json.dumps(table,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
