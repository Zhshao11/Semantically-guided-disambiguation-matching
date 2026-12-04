from pathlib import Path
import hashlib,subprocess,sys,tarfile
archive=Path('/mnt/sda/zhushihao/k41_smoke_continuation_9d34759.tar.gz')
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='39c12ce78f0bcc7885bed07f291766502ed7a3f7e7be1371b13c8dd0baf75fe1'
root=Path('/mnt/sda/zhushihao/cardinality_4x1_smoke100_continuation_9d34759')
assert not root.exists();root.mkdir()
with tarfile.open(archive) as t:t.extractall(root)
original=Path('/mnt/sda/zhushihao/Semantically-guided-disambiguation-matching')
for name in ['reports','external']:(root/name).symlink_to(original/name,target_is_directory=True)
with (root/'console.log').open('x') as log:
    result=subprocess.run([str(original/'.venv/bin/python'),'-u','-m','scripts.complete_cardinality_4x1_smoke_audit',
        '--original-run','/mnt/sda/zhushihao/cardinality_4x1_smoke100_20261204_7347927/run','--source-manifest','execution_source.json'],
        cwd=root,stdout=log,stderr=subprocess.STDOUT)
print('continuation_exit_code',result.returncode,flush=True);sys.exit(result.returncode)
