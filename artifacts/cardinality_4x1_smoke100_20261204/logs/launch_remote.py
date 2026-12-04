from pathlib import Path
import subprocess,sys
root=Path('/mnt/sda/zhushihao/cardinality_4x1_smoke100_20261204_7347927')
assert root.is_dir()
assert not (root/'run').exists(), 'No implicit restart; inspect prior work'
assert not (root/'console.log').exists(), 'Previous launch evidence exists; inspect it'
with (root/'console.log').open('x') as log:
    result=subprocess.run(['/mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/.venv/bin/python','-u','-m','scripts.smoke_cardinality_4x1_100','--config','configs/cardinality_4x1_smoke100_20261204.json','--source-manifest','execution_source.json'],cwd=root,stdout=log,stderr=subprocess.STDOUT)
print('run_exit_code',result.returncode,flush=True)
sys.exit(result.returncode)
