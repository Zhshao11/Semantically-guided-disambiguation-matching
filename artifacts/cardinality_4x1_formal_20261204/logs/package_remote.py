from pathlib import Path
import hashlib,json,tarfile
root=Path('/mnt/sda/zhushihao/cardinality_4x1_formal_20261204_822a791')
run=root/'artifacts/cardinality_4x1_formal_20261204/run'
completion=json.loads((run/'completion.json').read_text())
assert completion['status']=='complete_and_stopped' and completion['progress']['actual_updates']==5000
exit_receipt=json.loads((root/'process_exit.json').read_text());assert exit_receipt['exit_code']==0
assert not (root/'delivery.tar.gz').exists()
paths={}
for path in sorted(run.rglob('*')):
    if path.is_file():paths[str(Path('run')/path.relative_to(run))]=path
for name in ['console.log','launch.json','process_exit.json']:paths['logs/'+name]=root/name
family=root/'reports/os_family_baseline_20261126'
for name in ['freeze_receipt.json','native256_train.jsonl','native256_val.jsonl']:paths['data_manifests/'+name]=family/name
manifest={name:dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size) for name,path in paths.items()}
receipt=root/'remote_output_hashes.json';receipt.write_text(json.dumps(manifest,indent=2)+'\n')
with tarfile.open(root/'delivery.tar.gz','w:gz') as tar:
    for name,path in paths.items():tar.add(path,arcname=name)
    tar.add(receipt,arcname='remote_output_hashes.json')
archive=root/'delivery.tar.gz'
print(json.dumps(dict(archive_path=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),bytes=archive.stat().st_size,files=len(paths),status='complete_and_stopped')),flush=True)
