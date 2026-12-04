from pathlib import Path
import hashlib,json,tarfile
main=Path('/mnt/sda/zhushihao/cardinality_4x1_smoke100_20261204_7347927')
continuation=Path('/mnt/sda/zhushihao/cardinality_4x1_smoke100_continuation_9d34759')
assert json.loads((continuation/'recovery/completion.json').read_text())['total_real_optimizer_updates']==102
paths={}
for prefix,directory in [('run',main/'run'),('recovery',continuation/'recovery')]:
    for path in sorted(directory.rglob('*')):
        if path.is_file():paths[str(Path(prefix)/path.relative_to(directory))]=path
paths['logs/main_console.log']=main/'console.log';paths['logs/continuation_console.log']=continuation/'console.log'
manifest={name:dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size) for name,path in paths.items()}
manifest_path=continuation/'result_hashes.json';manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
archive=continuation/'results.tar.gz'
assert not archive.exists()
with tarfile.open(archive,'w:gz') as t:
    for name,path in paths.items():t.add(path,arcname=name)
    t.add(manifest_path,arcname='result_hashes.json')
print(json.dumps(dict(sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),bytes=archive.stat().st_size,files=len(paths))),flush=True)
