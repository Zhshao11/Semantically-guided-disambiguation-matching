import copy
import json

import pytest

from sdgm.locator_training_history import ZERO_CHAIN,recover_training_history,schedule_chain


def history(n=4,skips=(2,)):
    rows=[];chain=ZERO_CHAIN;updates=0;skipped=0
    for step in range(1,n+1):
        skip=step in skips;updates+=int(not skip);skipped+=int(skip)
        schedule=dict(sample_ids=['train_'+str(step)],query_indices=[step,3],epoch=1)
        chain=schedule_chain(chain,schedule)
        rows.append(dict(iterations=step,optimizer_updates=updates,skipped_updates=skipped,
            skipped_update=skip,schedule=schedule,schedule_sha256=chain))
    return rows


def save(path,rows):path.write_text(''.join(json.dumps(r)+'\n' for r in rows))


def cp(row):return {k:row[k] for k in ['iterations','optimizer_updates','skipped_updates']}


def test_correct_prefix_and_final_digest(tmp_path):
    path=tmp_path/'history.jsonl';rows=history();save(path,rows);before=path.read_bytes()
    r=recover_training_history(path,cp(rows[-1]),rows[-1]['schedule_sha256'])
    assert r['committed_records']==4 and r['discarded_bytes']==0 and path.read_bytes()==before


@pytest.mark.parametrize('kind',['sample','query','per_row_digest','final_digest','counter','skip_flag','checkpoint_counter'])
def test_continuous_numbers_cannot_hide_modified_history(tmp_path,kind):
    path=tmp_path/'history.jsonl';rows=history();progress=cp(rows[-1]);chain=rows[-1]['schedule_sha256']
    if kind=='sample':rows[1]['schedule']['sample_ids']=['changed']
    if kind=='query':rows[2]['schedule']['query_indices']=[17,19]
    if kind=='per_row_digest':rows[1]['schedule_sha256']='0'*64
    if kind=='final_digest':chain='0'*64
    if kind=='counter':rows[2]['optimizer_updates']+=1;rows[2]['skipped_updates']-=1
    if kind=='skip_flag':rows[1]['skipped_update']=False
    if kind=='checkpoint_counter':progress['optimizer_updates']+=1;progress['skipped_updates']-=1
    save(path,rows);before=path.read_bytes()
    with pytest.raises(ValueError):recover_training_history(path,progress,chain)
    assert path.read_bytes()==before and not list(tmp_path.glob('*.bin'))


def test_valid_checkpoint_complete_uncommitted_rows_and_last_half_json(tmp_path):
    path=tmp_path/'history.jsonl';rows=history(6);save(path,rows)
    tail=b'{"iterations": 7, "optimizer_updates": '
    with path.open('ab') as stream:stream.write(tail)
    prefix=''.join(json.dumps(r)+'\n' for r in rows[:4]).encode();old=path.read_bytes()
    r=recover_training_history(path,cp(rows[3]),rows[3]['schedule_sha256'])
    assert path.read_bytes()==prefix and r['discarded_complete_records']==2
    assert r['discarded_final_partial_json'] and r['discarded_bytes']==len(old)-len(prefix)
    assert open(r['tail_backup'],'rb').read()==old[len(prefix):]


@pytest.mark.parametrize('kind',['partial','corrupt','missing','blank'])
def test_checkpoint_covered_damage_never_treated_as_tail(tmp_path,kind):
    path=tmp_path/'history.jsonl';rows=history();save(path,rows)
    if kind=='partial':path.write_text(json.dumps(rows[0])+'\n'+json.dumps(rows[1])[:30])
    if kind=='corrupt':path.write_text(json.dumps(rows[0])+'\n{bad}\n'+json.dumps(rows[2])+'\n'+json.dumps(rows[3])+'\n')
    if kind=='missing':save(path,rows[1:])
    if kind=='blank':path.write_text('\n'+''.join(json.dumps(r)+'\n' for r in rows[1:]))
    before=path.read_bytes()
    with pytest.raises(ValueError):recover_training_history(path,cp(rows[-1]),rows[-1]['schedule_sha256'])
    assert before==path.read_bytes()


def test_invalid_complete_tail_and_duplicate_committed_record_rejected(tmp_path):
    rows=history();path=tmp_path/'history.jsonl';save(path,rows+[rows[-1]])
    with pytest.raises(ValueError,match='recurrence'):recover_training_history(path,cp(rows[-1]),rows[-1]['schedule_sha256'])
    save(path,rows)
    with path.open('a') as f:f.write('{bad}\n')
    with pytest.raises(ValueError,match='malformed complete'):recover_training_history(path,cp(rows[-1]),rows[-1]['schedule_sha256'])


def test_zero_checkpoint_and_only_uncommitted_partial_tail(tmp_path):
    path=tmp_path/'history.jsonl';path.write_bytes(b'{')
    r=recover_training_history(path,dict(iterations=0,optimizer_updates=0,skipped_updates=0),ZERO_CHAIN)
    assert path.read_bytes()==b'' and r['discarded_final_partial_json']


def test_normalization_key_order_same_schedule_digest(tmp_path):
    rows=history();path=tmp_path/'history.jsonl'
    rows=[dict(reversed(list(row.items()))) for row in rows]
    for row in rows:row['schedule']=dict(reversed(list(row['schedule'].items())))
    save(path,rows);recover_training_history(path,cp(rows[-1]),rows[-1]['schedule_sha256'])
