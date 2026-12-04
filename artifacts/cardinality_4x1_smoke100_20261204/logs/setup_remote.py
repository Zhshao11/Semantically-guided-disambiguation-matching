import hashlib,pathlib,tarfile
archive=pathlib.Path('/mnt/sda/zhushihao/cardinality_4x1_smoke100_20261204_7347927.tar.gz')
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='70e78699e46658fa9ff6096af1ba0cd814105aa1d427a96dd42aa7fcf997e7bc'
root=pathlib.Path('/mnt/sda/zhushihao/cardinality_4x1_smoke100_20261204_7347927')
assert not root.exists();root.mkdir()
with tarfile.open(archive) as t:t.extractall(root)
original=pathlib.Path('/mnt/sda/zhushihao/Semantically-guided-disambiguation-matching')
for name in ['reports','external']:(root/name).symlink_to(original/name,target_is_directory=True)
print('Source package SHA verified; isolated directory created; original sources linked; no updates yet',flush=True)
