from pathlib import Path
import datetime,hashlib,json,os,subprocess,sys,tarfile,time
archive=Path('/mnt/sda/zhushihao/cardinality_4x1_formal_20261204_822a791.tar.gz')
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='bdc47efce22b0cd1d1c58c01abd98c86c99b31b5dbbf336a8c649d9f86ccb484'
root=Path('/mnt/sda/zhushihao/cardinality_4x1_formal_20261204_822a791')
assert not root.exists(),'No implicit restart; inspect existing formal state'
root.mkdir()
with tarfile.open(archive) as t:t.extractall(root)
original=Path('/mnt/sda/zhushihao/Semantically-guided-disambiguation-matching')
for name in ['reports','external']:(root/name).symlink_to(original/name,target_is_directory=True)
command=[str(original/'.venv/bin/python'),'-u','-m','scripts.train_cardinality_4x1_formal','--config','configs/cardinality_4x1_formal_20261204.json','--source-manifest','execution_source.json']
start=time.perf_counter();receipt=dict(start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=command,cwd=str(root),launch_pid=os.getpid(),fresh_only=True)
(root/'launch.json').write_text(json.dumps(receipt,indent=2)+'\n')
with (root/'console.log').open('x') as log:
    process=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
    receipt['child_pid']=process.pid;(root/'launch.json').write_text(json.dumps(receipt,indent=2)+'\n')
    status=process.wait()
receipt.update(exit_code=status,elapsed_seconds=time.perf_counter()-start,end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(root/'process_exit.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt),flush=True);sys.exit(status)
