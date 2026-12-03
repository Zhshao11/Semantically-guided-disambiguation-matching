"""Prepared paired1x1/4x1 evaluation summary, no inference or checkpoint selection."""
import argparse
import json
from pathlib import Path

import numpy as np
from scripts.summarize_four_branch_localization import paired_bootstrap,transitions


def paired_summary(old,new):
    if len(old)!=len(new):raise ValueError('Different pair denominators')
    for a,b in zip(old,new):
        for key in ['sample_id','source_group_id','domain_fingerprint']:
            if a[key]!=b[key]:raise ValueError('Pair/domain identity mismatch: '+key)
    groups=[r['source_group_id'] for r in old];result={}
    for stage in ['coarse','final']:
        before=np.array([r[stage+'_success'] for r in old],bool)
        after=np.array([r[stage+'_success'] for r in new],bool)
        result[stage]=dict(pairs=len(old),reference1x1_success=int(before.sum()),new4x1_success=int(after.sum()),
            **transitions(before,after),paired_group_bootstrap=paired_bootstrap(before[:,None],after[:,None],groups,2026112904,2000))
    return result


def additional_fixed_slots(archived,new):
    if len(archived)!=len(new):raise ValueError('Different reference denominator')
    for a,b in zip(archived,new):
        for key in ['sample_id','source_group_id','domain_fingerprint']:
            if a[key]!=b[key]:raise ValueError('Fixed-slot reference identity mismatch')
    result=[];groups=[r['source_group_id'] for r in new]
    for stage in ['coarse','final']:
        before=np.asarray([r[stage+'_success'] for r in archived],bool)
        after=np.asarray([r[stage+'_success'] for r in new],bool)
        bootstrap=paired_bootstrap(before,np.repeat(after[:,None],4,axis=1),groups,2026112904,2000)
        for h in range(4):
            result.append(dict(stage=stage,fixed_slot=h+1,pairs=len(new),reference_success=int(before[:,h].sum()),
                new4x1_success=int(after.sum()),**transitions(before[:,h],after),interval95_pp=bootstrap['interval95_pp'][h]))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new',default='artifacts/cardinality_4x1_20261203/run/evaluation/development_5000.jsonl')
    parser.add_argument('--output',required=True);args=parser.parse_args()
    old=Path('artifacts/cardinality_1x1_20261203/run/evaluation/development_5000.jsonl')
    read=lambda p:[json.loads(s) for s in Path(p).read_text().splitlines()]
    result=paired_summary(read(old),read(args.new))
    result['additional4x4_fixed_slots']=additional_fixed_slots(read('artifacts/four_branch_localization_20261203/run/evaluation/pairs.jsonl'),read(args.new))
    Path(args.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
