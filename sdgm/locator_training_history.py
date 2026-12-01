"""Strict checkpoint-bound history validation before any resume-tail cleanup."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .deferred_identity import digest_json

COUNTERS = ('iterations', 'optimizer_updates', 'skipped_updates')
ZERO_CHAIN = '0'*64


def progress_value(value, field='checkpoint.progress'):
    if not isinstance(value,dict) or set(value)!=set(COUNTERS):
        raise ValueError(field+': exactly three progress counters required')
    if any(type(value[k]) is not int or value[k]<0 for k in COUNTERS):
        raise ValueError(field+': nonnegative integer counters required')
    if value['iterations']!=value['optimizer_updates']+value['skipped_updates']:
        raise ValueError(field+': iterations must equal updates plus skips')
    return {k:value[k] for k in COUNTERS}


def schedule_chain(previous, schedule):
    if not isinstance(schedule,dict):raise ValueError('schedule: expected object')
    return hashlib.sha256((previous+digest_json(schedule)).encode()).hexdigest()


def validate_record(row, previous_progress, previous_digest, field):
    if not isinstance(row,dict):raise ValueError(field+': expected JSON object')
    try:
        actual=progress_value({k:row[k] for k in COUNTERS},field)
        skip=row['skipped_update']
        if type(skip) is not bool:raise ValueError(field+'.skipped_update: boolean required')
        expected=dict(iterations=previous_progress['iterations']+1,
            optimizer_updates=previous_progress['optimizer_updates']+int(not skip),
            skipped_updates=previous_progress['skipped_updates']+int(skip))
        if actual!=expected:raise ValueError(field+': update/skip recurrence mismatch')
        chain=schedule_chain(previous_digest,row['schedule'])
        if row['schedule_sha256']!=chain:raise ValueError(field+'.schedule_sha256: schedule content/chain mismatch')
    except KeyError as exc:raise ValueError(field+': missing '+str(exc)) from exc
    return actual,chain


def recover_training_history(path, checkpoint_progress, checkpoint_digest, *, truncate=True):
    """Validate N committed physical records, THEN inspect uncommitted tail.

    No prefix corruption (including a partial JSON line) can be discarded. A
    final unterminated malformed JSON fragment is removable only AFTER all N
    committed records have matched their counters and the checkpoint chain.
    Complete tail records must continue the same recurrence/chain. Duplicate or
    reordered committed records in the tail are rejected. Removed bytes are
    preserved in a content-addressed side file. No file changes on validation
    failure. This detects corruption/mismatch, not malicious authentication.
    """
    path=Path(path);checkpoint=progress_value(checkpoint_progress)
    if not isinstance(checkpoint_digest,str) or len(checkpoint_digest)!=64 or any(c not in '0123456789abcdef' for c in checkpoint_digest):
        raise ValueError('checkpoint.schedule_sha256: lowercase SHA256 required')
    raw=path.read_bytes();lines=raw.splitlines(keepends=True)
    count=checkpoint['iterations']
    if len(lines)<count:raise ValueError('history: checkpoint-covered records missing')
    previous=dict(iterations=0,optimizer_updates=0,skipped_updates=0);chain=ZERO_CHAIN
    for index in range(count):
        try:row=json.loads(lines[index])
        except (ValueError,UnicodeDecodeError) as exc:
            raise ValueError(f'history[{index+1}]: checkpoint-covered JSON is incomplete or corrupt') from exc
        previous,chain=validate_record(row,previous,chain,f'history[{index+1}]')
    if previous!=checkpoint:raise ValueError('history: last committed counters disagree with checkpoint')
    if chain!=checkpoint_digest:raise ValueError('history: final schedule chain disagrees with checkpoint')
    tail=lines[count:];complete_tail=0;partial_tail=False
    tail_progress=previous;tail_chain=chain
    for index,line in enumerate(tail):
        try:row=json.loads(line)
        except (ValueError,UnicodeDecodeError) as exc:
            if index==len(tail)-1 and not line.endswith((b'\n',b'\r')):
                partial_tail=True
                break
            raise ValueError('history tail: malformed complete record; not a confirmed interrupted EOF fragment') from exc
        tail_progress,tail_chain=validate_record(row,tail_progress,tail_chain,f'uncommitted_tail[{index+1}]')
        complete_tail+=1
    discarded=b''.join(tail)
    receipt=dict(verified_progress=checkpoint,verified_schedule_sha256=chain,
        committed_records=count,discarded_complete_records=complete_tail,
        discarded_final_partial_json=partial_tail,discarded_bytes=len(discarded),tail_backup=None)
    if truncate and discarded:
        backup=path.with_name(path.name+'.uncommitted_'+hashlib.sha256(discarded).hexdigest()+'.bin')
        if backup.exists():
            if backup.read_bytes()!=discarded:raise ValueError('history tail backup collision')
        else:
            with backup.open('xb') as stream:stream.write(discarded)
        kept=b''.join(lines[:count])
        if kept and not kept.endswith(b'\n'):kept+=b'\n'
        handle,tmp=tempfile.mkstemp(prefix=path.name+'.verified_',dir=path.parent)
        try:
            with os.fdopen(handle,'wb') as stream:stream.write(kept)
            os.replace(tmp,path)
        finally:
            if Path(tmp).exists():Path(tmp).unlink()
        receipt['tail_backup']=str(backup)
    return receipt
