"""Lazy role-capability dataset adapter. No import-time image reads/preload."""
from pathlib import Path

import numpy as np

from .module_protocol import RoleAccess, Permissions, digest, draw_training_affine


def generate_inputs(optical_uint8, sar_uint8, A_forward):
    """In-memory warp; input generation may use reference, inference may not."""
    from .os8044_reference.geomcore.geometry import warp_image
    for x in [optical_uint8, sar_uint8]:
        if np.shape(x) != (256, 256) or np.asarray(x).dtype != np.uint8:
            raise ValueError('Native256 grayscale uint8 required')
    sar_aug, valid1 = warp_image(sar_uint8, A_forward, (256, 256), mask_min_weight=.999)
    return dict(optical_unit=optical_uint8.astype(np.float32)/255., sar_aug_unit=sar_aug.astype(np.float32)/255.,
                valid0=np.ones((256, 256), bool), valid1=valid1)


class AuthorizedPairs:
    """Future lazy reads check permission+role+path before opening any bytes.

    No parent OSPairs(preload=True), FullSplit or historical TrainSubset. The
    reference matrix is returned separately from the inference input object.
    """
    def __init__(self, bundle, dataset_root, permissions=Permissions()):
        self.bundle = bundle
        self.access = RoleAccess(dataset_root, bundle.roles, bundle.engineering, permissions)

    def sample(self, action, pair_id, *, presentation=None):
        paths = self.access.paths(action, pair_id)  # MUST be before image bytes/decoder.
        role, record = self.access.records[pair_id]
        if action == 'training':
            if presentation is None or presentation['pair_id'] != pair_id:
                raise ValueError('Training requires the full-parent presentation token')
            token = presentation['presentation_token']
            if token != presentation['epoch']*8044+presentation['parent_position']:
                raise ValueError('Filtered rank cannot replace parent presentation_token')
            matrix = draw_training_affine(pair_id, token)
        elif action in ('module_val', 'module_test'):
            matrix = np.asarray(self.bundle.saved_instance(role, pair_id)['A_forward'], np.float64)
        elif action == 'engineering_zero':
            # No historical8 fallback. Bind deterministic parent epoch0 position.
            from .module_protocol import ParentStream
            stream = ParentStream(self.bundle.parent_plan['train'], {pair_id})
            position = stream.order().index(next(i for i, r in enumerate(stream.records) if r['pair_id'] == pair_id))
            matrix = draw_training_affine(pair_id, position)
        else:
            raise PermissionError('Statistics/calibration must use separately registered train-only sampling')
        import cv2
        images = []
        for side, path in zip(['optical', 'sar'], paths):
            self.access.check_path(action, pair_id, path)
            if digest(path) != record[side+'_sha256']:
                raise ValueError('Input file identity mismatch')
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None or image.shape != (256, 256) or image.dtype != np.uint8:
                raise ValueError('Invalid native256 grayscale image')
            images.append(image)
        return generate_inputs(*images, matrix), dict(pair_id=pair_id, parent_group=self.bundle.groups[pair_id],
            module_role=role, parent_original_split='train', A_forward=matrix.copy(),
            reference_origin='saved_matrix' if action in ['module_val', 'module_test'] else 'parent_online_seed',
            input_hashes=[record['optical_sha256'], record['sar_sha256']])
