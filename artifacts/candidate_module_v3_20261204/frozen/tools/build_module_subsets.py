"""Metadata-only module splits from ORIGINAL TRAIN. Never decode images.

No official validation/test record is selected. Parent groups are indivisible;
all raw records in each chosen group are retained, including duplicates.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import copy
import hashlib
import json
import numpy as np


PARENT_RATIO={'train':8044,'val':952,'test':1696}
TRAIN_TARGET=1500
# Round supplementary validation/test quotas to the nearest four-record unit;
# parent records are indivisible4/8 groups. Fixed source ratios are unchanged.
TARGETS={'module_train':TRAIN_TARGET,
         'module_val':4*((TRAIN_TARGET*952+2*8044)//(4*8044)),
         'module_test':4*((TRAIN_TARGET*1696+2*8044)//(4*8044))}
assert TARGETS=={'module_train':1500,'module_val':176,'module_test':316}
SEED=2026120401


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(records):
    return hashlib.sha256(json.dumps(records,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
def write(path,data):
    path=Path(path)
    if path.exists():
        if json.loads(path.read_text())!=json.loads(json.dumps(data,ensure_ascii=False,allow_nan=False)):
            raise FileExistsError('Frozen output differs; create a NEW protocol directory/version: '+str(path))
        return
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def ranked(ids):
    return sorted(ids,key=lambda g:(hashlib.sha256(f'OS8044-module-train-only-ratio-v2/{SEED}/{g}'.encode()).hexdigest(),g))


def build(root):
    root=Path(root);refs=root/'references'
    parent= json.loads((refs/'OSdataset_256实验配置_v1.json').read_text())
    assert sha(refs/'OSdataset_256实验配置_v1.json')=='226cd6b47315549caaf78e6326b74eec3f28d566ead5ee86506cb61930eacfa7'
    assert sha(refs/'光学SAR配准评价协议_v1.1.md')=='5ec68f145dae7dd164a81e3502cc6bce896a5410d9a99049d94260f63acd719e'
    for name in ['plan.json','groups.json','data_config.json']:
        assert sha(refs/name)==parent['frozen_references']['files'][name]['sha256'],name
    assert sha(refs/'freeze.json')=='d47152957e35fe91f8f315a94e3c4acfcde38399908a4fdb46b7cd7a9c2f6631'
    plan=json.loads((refs/'plan.json').read_text());groups=json.loads((refs/'groups.json').read_text())
    assert {s:len(plan[s]) for s in ['train','val','test']}=={'train':8044,'val':952,'test':1696}
    assert canonical(plan['val'])==parent['frozen_references']['val_records_canonical_sha256']
    assert canonical(plan['test'])==parent['frozen_references']['test_records_canonical_sha256']
    all_records=[r for s in ['train','val','test'] for r in plan[s]]
    assert len({r['pair_id'] for r in all_records})==10692 and set(groups)=={r['pair_id'] for r in all_records}
    # Full parent split integrity: exact file hashes and authoritative group IDs.
    shared=[]
    for field in ['optical_sha256','sar_sha256']:
        seen=defaultdict(set)
        for split in ['train','val','test']:
            for r in plan[split]:seen[r[field]].add(split)
        shared.extend((field,h,sorted(s)) for h,s in seen.items() if len(s)>1)
    assert not shared,'Parent file-content overlap requires resolution, not silent filtering'
    split_groups={s:{groups[r['pair_id']] for r in plan[s]} for s in ['train','val','test']}
    for a,b in [('train','val'),('train','test'),('val','test')]:assert not split_groups[a]&split_groups[b]
    train=plan['train'];by_group=defaultdict(list)
    for i,r in enumerate(train):
        assert r['split']=='train' and '/train/' in r['pair_id']
        by_group[groups[r['pair_id']]].append(i)
    # Shared source OR target file between train parents becomes one indivisible
    # leakage component. No renumbering/reassignment of any original parent ID.
    leader={g:g for g in by_group}
    def find(g):
        while leader[g]!=g:leader[g]=leader[leader[g]];g=leader[g]
        return g
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:leader[max(a,b)]=min(a,b)
    for field in ['optical_sha256','sar_sha256']:
        seen={}
        for r in train:
            group=groups[r['pair_id']];digest=r[field]
            if digest in seen:union(group,seen[digest])
            else:seen[digest]=group
    components=defaultdict(list)
    for group in by_group:components[find(group)].append(group)
    # Never split a linked component to force an exact budget. This fixed
    # snapshot has one original group per component; new snapshots must review.
    assert all(len(v)==1 for v in components.values()),'Linked parents need a new group-budget version'
    order=ranked(by_group);remaining=list(order);selected={}
    # Training is1500; nearest-four supplementary quotas are176/316.
    # Preserve every entire4/8-record parent. Fixed ranked first-fit reaches the
    # exact target and returns oversized groups to the pool, never splits them.
    for role,target in TARGETS.items():
        selected[role]=set();capacity=target
        for group in remaining:
            size=len(by_group[group])
            if size<=capacity:
                selected[role].add(group);capacity-=size
        assert capacity==0,'Whole-parent allocation cannot meet target; create a reviewed new version'
        remaining=[g for g in remaining if g not in selected[role]]
    assert set.union(*selected.values()).isdisjoint(remaining)
    assert set.union(*selected.values())|set(remaining)==set(by_group)
    records={role:[copy.deepcopy(r) for r in train if groups[r['pair_id']] in selected[role]] for role in TARGETS}
    for role,target in TARGETS.items():
        assert len(records[role])==target
        assert records[role]==[r for r in train if groups[r['pair_id']] in selected[role]]
    roles=list(TARGETS)
    for i,a in enumerate(roles):
        for b in roles[i+1:]:
            assert not selected[a]&selected[b]
            for field in ['pair_id','optical_sha256','sar_sha256']:
                assert not {r[field] for r in records[a]}&{r[field] for r in records[b]}
    chosen_train=ranked(selected['module_train'])
    smoke=[train[by_group[g][0]] for g in chosen_train[:8]]
    smoke_ids={r['pair_id'] for r in smoke}
    smoke=[r for r in train if r['pair_id'] in smoke_ids]
    # Resource proxy ONLY uses the module validation portion of official train.
    resource_groups=ranked(selected['module_val'])[:8]
    resource=[train[by_group[g][0]]['pair_id'] for g in resource_groups]
    index={r['pair_id']:i for i,r in enumerate(train)}
    destination=root/'subsets';destination.mkdir(exist_ok=True)
    subset_plan=dict(schema='osdataset_module_train_only_plan.v3',roles=records,
                     smoke_train8=smoke,official_val_selected=0,official_test_selected=0)
    write(destination/'subset_plan.json',subset_plan)
    selected_map={r['pair_id']:groups[r['pair_id']] for rr in records.values() for r in rr}
    write(destination/'groups.json',selected_map)
    membership={role:[dict(pair_id=r['pair_id'],parent_group=groups[r['pair_id']],parent_split='train',parent_plan_index=index[r['pair_id']]) for r in rr] for role,rr in records.items()}
    write(destination/'membership.json',membership)
    instances={}
    for role in ['module_val','module_test']:
        instances[role]=[]
        for record in records[role]:
            token=f"2026120402/{record['pair_id']}/{role}/OS8044-module-fixed-v2"
            seed=int.from_bytes(hashlib.sha256(token.encode()).digest()[:8],'little')
            rng=np.random.default_rng(seed)
            angle=float(rng.uniform(-10,10));scale=float(rng.uniform(.9,1.1))
            translation=rng.uniform(-16,16,size=2);shear=rng.uniform(-5,5,size=2)
            a=np.deg2rad(angle)
            rotation=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
            h=np.array([[1.,np.tan(np.deg2rad(shear[0]))],[np.tan(np.deg2rad(shear[1])),1.]])
            linear=rotation@h@np.diag([scale,scale]);center=np.array([127.5,127.5])
            matrix=np.column_stack([linear,center+translation-linear@center])
            assert np.isfinite(matrix).all() and np.linalg.det(linear)>0
            instances[role].append(dict(pair_id=record['pair_id'],parent_group=groups[record['pair_id']],
                A_forward=matrix.tolist(),parameters=dict(rotation_deg=angle,uniform_scale=scale,
                translation_px=translation.tolist(),shear_deg=shear.tolist()),augmentation_seed=str(seed),
                transform_origin='OS8044-module-fixed-v2_train_partition',parent_record_index=index[record['pair_id']]))
    write(destination/'evaluation_instances.json',dict(schema='module_frozen_evaluation_instances.v2',
        algorithm_numpy_version=np.__version__,coordinate_direction='optical_nominal_original_to_SAR_aug',instances=instances))
    for role,rr in records.items():
        path=destination/(role+'.jsonl')
        text=''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rr)
        if path.exists():
            if path.read_text()!=text:raise FileExistsError('Frozen JSONL differs; use a new protocol version')
        else:path.write_text(text)
    write(destination/'smoke_train8.json',smoke)
    write(destination/'unused_original_train.json',dict(
        purpose='excluded from all training, calibration, validation, testing and timing in this module version',
        pairs=[r['pair_id'] for r in train if groups[r['pair_id']] in set(remaining)],
        parent_groups=sorted(remaining)))
    active={role:dict(pairs=len(rr),parent_groups=len(selected[role]),parent_split='train',record_canonical_sha256=canonical(rr)) for role,rr in records.items()}
    freeze=dict(schema='osdataset_module_subset_freeze.v3',subset_seed=SEED,
        selection='train fixed1500; val=round_to4(1500*952/8044)=176; test=round_to4(1500*1696/8044)=316; preserve existing SHA256(OS8044-module-train-only-ratio-v2/{seed}/{group_id}) ranking; whole-parent ranked first-fit by role; records filter parent order',
        parent_ratio=PARENT_RATIO,target_pairs=TARGETS,all_original_train_records_partitioned=False,
        unused_original_train_pairs=sum(len(by_group[g]) for g in remaining),unused_original_train_groups=len(remaining),
        original_train_group_count=len(by_group),original_train_group_size_histogram=dict(Counter(map(len,by_group.values()))),
        selected=active,smoke_pairs=8,parent_group_disjoint=True,selected_pair_ids_disjoint=True,
        selected_source_file_hashes_disjoint=True,selected_target_file_hashes_disjoint=True,
        all_selected_records_from_original_train=True,all_selected_parent_records_retained=True,
        original_val_image_accessed=False,original_test_image_accessed=False,any_image_decoded=False,
        original_val_selected=0,original_test_selected=0,
        limitations=['file SHA overlap is checked; no new decoded pixel/near-duplicate/geographic audit was performed',
                    'group IDs are the supplied512-parent grouping, not verified original geographic scenes',
                    'initial checkpoint training exposure must be audited separately; new split does not erase prior training'],
        files={str(p.relative_to(root)):sha(p) for p in destination.iterdir() if p.is_file() and p.name!='freeze.json'})
    write(destination/'freeze.json',freeze)
    return parent,active,resource,freeze


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);args=p.parse_args()
    _,active,resource,_=build(args.root)
    print(json.dumps(dict(subsets=active,resource_pair_ids=resource,images_decoded=0,official_val_selected=0,official_test_selected=0),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
