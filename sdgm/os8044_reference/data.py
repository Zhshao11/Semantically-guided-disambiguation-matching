"""Gray uint8 OS pairs, raw records retained; online train and frozen val/test affine."""
import hashlib
from pathlib import Path
import cv2
import numpy as np
from torch.utils.data import Dataset
from .geomcore.geometry import affine_from_parameters, warp_image


def draw_affine(seed, pair_id, token, aug):
    key = f'{seed}/{pair_id}/{token}/OS8044-online-v1'
    local_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(local_seed)
    angle = rng.uniform(*aug['rotation_deg'])
    scale = rng.uniform(*aug['uniform_scale'])
    translation = rng.uniform(*aug['translation_px_each_axis'], size=2)
    shear = np.tan(np.deg2rad(rng.uniform(*aug['shear_deg_each_axis'], size=2)))
    return affine_from_parameters(256, 256, angle, (scale, scale), shear, translation)


class OSPairs(Dataset):
    def __init__(self, root, records, config, split, preload=True):
        self.root, self.records, self.config, self.split = Path(root).resolve(), records, config, split
        self.verified = set()
        self.cache = [self.read(i) for i in range(len(records))] if preload else None

    def __len__(self):
        return len(self.records)

    def read(self, index):
        r = self.records[index]
        images = []
        for modality in ['optical', 'sar']:
            p = (self.root / r[f'{modality}_path']).resolve()
            if not p.is_relative_to(self.root):
                raise ValueError('Image path escaped dataset root')
            if index not in self.verified:
                assert hashlib.sha256(p.read_bytes()).hexdigest() == r[f'{modality}_sha256'], p
            image = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if image is None or image.shape != (256, 256) or image.dtype != np.uint8:
                raise ValueError(f'Invalid grayscale uint8 patch: {p}')
            images.append(image)
        self.verified.add(index)
        return images

    def __getitem__(self, key):
        index, token = key if isinstance(key, tuple) else (key, key)
        r = self.records[index]
        optical, sar = self.cache[index] if self.cache is not None else self.read(index)
        matrix = (draw_affine(self.config['seed'], r['pair_id'], token, self.config['augmentation'])
                  if self.split == 'train' else np.asarray(r['A_forward'], np.float64))
        augmented, valid = warp_image(sar, matrix,
            mask_min_weight=self.config['augmentation']['valid_mask_min_weight'])
        return dict(pair_id=r['pair_id'], optical=optical, sar=augmented,
                    matrix=matrix, valid0=np.ones((256, 256), bool), valid1=valid)


def collate(samples):
    import torch
    return dict(image0=torch.from_numpy(np.stack([s['optical'] for s in samples]))[:, None].float() / 255,
                image1=torch.from_numpy(np.stack([s['sar'] for s in samples]))[:, None].float() / 255,
                A=torch.from_numpy(np.stack([s['matrix'] for s in samples])).float(),
                valid0=torch.from_numpy(np.stack([s['valid0'] for s in samples])),
                valid1=torch.from_numpy(np.stack([s['valid1'] for s in samples])),
                pair_names=[s['pair_id'] for s in samples])


def worker_init(worker_id):
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
