"""Train-only bounded loader checks; no validation manifest or optimizer."""
import hashlib
import json

import numpy as np
from PIL import Image
import pytest
import torch

from scripts.check_four_branch_zero_update import TrainSubset
from sdgm.os_family_data import OSFamilyDataset


def dataset_fixture(tmp_path):
    rows = []
    for index in range(4):
        row = dict(sample_id='train/'+str(index),family_id='family'+str(index),split='train',native_size=256)
        for side in ['optical','sar']:
            path = tmp_path/(side+str(index)+'.png')
            Image.fromarray(np.full((256,256),30+index,dtype=np.uint8)).save(path)
            row[side+'_path'] = str(path)
            row[side+'_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(row)
    manifest = tmp_path/'native256_train.jsonl'
    manifest.write_text('\n'.join(json.dumps(row) for row in rows)+'\n')
    (tmp_path/'freeze_receipt.json').write_text(json.dumps(dict(frozen_files={
        'native256_train.jsonl':hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'native256_val.jsonl':'must_not_be_opened','native256_test.jsonl':'must_not_be_opened'})))
    parent = dict(seed=2026112601,evaluation_seed=2026112602,
                  training_affine=dict(rotation_degrees=[-20,20],scale=[.9,1.1],translation_pixels=[-16,16]))
    policy = dict(families=2,expected_train_pairs=4,expected_train_families=4,selection_seed=3,epoch=1)
    return parent,policy,manifest


def test_bounded_subset_never_requires_val_test_and_preserves_original_preprocessing(tmp_path):
    parent,policy,_ = dataset_fixture(tmp_path)
    subset = TrainSubset(tmp_path,parent,policy)
    assert len(subset) == 2 and subset.arrays.shape == (2,2,256,256)
    assert len({row['family_id'] for row in subset.records}) == 2
    assert not (tmp_path/'native256_val.jsonl').exists()
    reference = OSFamilyDataset.__new__(OSFamilyDataset)
    reference.__dict__.update(subset.__dict__)
    for i in range(2):
        assert subset.transform_record(i) == reference.transform_record(i)
        actual,expected = subset[i],reference[i]
        for name in ['optical','sar','matrix','source_support','target_support']:
            torch.testing.assert_close(actual[name],expected[name],atol=0,rtol=0)


def test_train_manifest_hash_mismatch_fails_before_image_loading(tmp_path):
    parent,policy,manifest = dataset_fixture(tmp_path)
    manifest.write_text(manifest.read_text()+'\n')
    with pytest.raises(ValueError,match='identity mismatch'):
        TrainSubset(tmp_path,parent,policy)


def test_non_train_row_is_rejected_even_if_manifest_hash_matches(tmp_path):
    parent,policy,manifest = dataset_fixture(tmp_path)
    manifest.write_text(manifest.read_text().replace('"split": "train"','"split": "val"',1))
    receipt = tmp_path/'freeze_receipt.json'
    value = json.loads(receipt.read_text())
    value['frozen_files']['native256_train.jsonl'] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    receipt.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='frozen train'):
        TrainSubset(tmp_path,parent,policy)
