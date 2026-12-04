"""OS256 module-v3 metadata, role capabilities and resumable parent stream.

No dataset image decoder, optimizer or model is imported/constructed here.
Frozen references are verified and consumed, never regenerated.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


REGISTERED = {
    'references/OSdataset_256实验配置_v1.json': '226cd6b47315549caaf78e6326b74eec3f28d566ead5ee86506cb61930eacfa7',
    'references/光学SAR配准评价协议_v1.1.md': '5ec68f145dae7dd164a81e3502cc6bce896a5410d9a99049d94260f63acd719e',
    'references/plan.json': '6a982d8af5b6c186b2224a6c521faf87d50c19864a8606947f32e8f2173d4caf',
    'references/groups.json': 'dda1fa5451f8d86b815769da8c9b7bc86c34b6aa692718a18370766da37cae80',
}
MODULE_SHA = 'dca2457eb0fc0324eb6fc729dd6eb3286a59cf51523cc6c874c9dcd05131a259'
PACKAGE_INDEX_SHA = 'aa6e27e6f0b24e621de29bf22d26e6b498d0ed1e99ef72f9d0089a701c796b8a'
ROLES = ('module_train', 'module_val', 'module_test')
IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def verify_files(root, files):
    root = Path(root).resolve()
    for relative, expected in files.items():
        p = (root/relative).resolve()
        if not p.is_relative_to(root) or p.suffix.lower() in IMAGE_SUFFIXES:
            raise ValueError('Metadata identity must not open images or escape package')
        if not p.is_file() or digest(p) != expected:
            raise ValueError('Missing or changed frozen reference: '+relative)


@dataclass(frozen=True)
class Permissions:
    """This delivery uses all-false permissions. No previous run grants carry over."""
    engineering_zero: bool = False
    training: bool = False
    fit_statistics: bool = False
    calibration: bool = False
    module_val: bool = False
    module_test: bool = False
    timing: bool = False
    optimizer: bool = False
    formal_training: bool = False

    def require(self, action):
        if not getattr(self, action, False):
            raise PermissionError('Module-v3 execution not authorized: '+action)


def validate_role_metadata(roles, groups):
    """Check IDs, provided parent groups and each SIDE's file digest; no pixels."""
    identities = {}
    for role, records in roles.items():
        ids = [r['pair_id'] for r in records]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate pair ID within '+role)
        if any(r['split'] != 'train' for r in records):
            raise ValueError('Module roles must come from official train')
        identities[role] = [set(ids), {groups[i] for i in ids},
                            {r['optical_sha256'] for r in records}, {r['sar_sha256'] for r in records}]
    for i, role in enumerate(ROLES):
        for other in ROLES[i+1:]:
            if any(a & b for a, b in zip(identities[role], identities[other])):
                raise ValueError('Cross-role pair/group/single-side SHA overlap')
    return {r: dict(pairs=len(roles[r]), parent_groups=len(identities[r][1])) for r in ROLES}


class ProtocolBundle:
    def __init__(self, root):
        self.root = Path(root).resolve()
        verify_files(self.root, {'files.sha256.json': PACKAGE_INDEX_SHA})
        index = read(self.root/'files.sha256.json')
        verify_files(self.root, index)
        verify_files(self.root, REGISTERED)
        verify_files(self.root, {'OSdataset_256模块验证配置_v3.json': MODULE_SHA})
        self.config = read(self.root/'OSdataset_256模块验证配置_v3.json')
        self.parent_config = read(self.root/'references/OSdataset_256实验配置_v1.json')
        parent = self.config['parent_protocol']
        if parent['experiment_sha256'] != REGISTERED[parent['experiment_file']] or parent['evaluation_sha256'] != REGISTERED[parent['evaluation_file']]:
            raise ValueError('Conflicting registered parent references')
        for k in ['coordinates', 'image_generation', 'common_geometry', 'evaluation_points', 'comparison']:
            if self.config[k] != self.parent_config[k]:
                raise ValueError('Conflicting inherited protocol section: '+k)
        freeze = read(self.root/'subsets/freeze.json')
        verify_files(self.root, freeze['files'])
        self.parent_plan = read(self.root/'references/plan.json')
        self.parent_groups = read(self.root/'references/groups.json')
        self.roles = read(self.root/'subsets/subset_plan.json')['roles']
        self.groups = read(self.root/'subsets/groups.json')
        self.membership = read(self.root/'subsets/membership.json')
        self.instances = read(self.root/'subsets/evaluation_instances.json')['instances']
        verify_files(self.root, {self.config['frozen_references']['module_evaluation']['file']:
                                self.config['frozen_references']['module_evaluation']['sha256']})
        self.engineering = read(self.root/'subsets/smoke_train8.json')
        self.counts = validate_role_metadata(self.roles, self.groups)
        if {k: len(v) for k, v in self.parent_plan.items() if k in ['train', 'val', 'test']} != dict(train=8044, val=952, test=1696):
            raise ValueError('Must retain full8044 parent plan, not legacy7912')
        by_id = {r['pair_id']: (i, r) for i, r in enumerate(self.parent_plan['train'])}
        selected = set()
        for role in ROLES:
            records = self.roles[role]
            expected = freeze['selected'][role]
            if expected != self.config['module_subsets']['active'][role]:
                raise ValueError('Subset freeze conflicts with registered v3 configuration')
            if self.counts[role] != dict(pairs=expected['pairs'], parent_groups=expected['parent_groups']):
                raise ValueError('Frozen counts differ')
            if canonical(records) != expected['record_canonical_sha256']:
                raise ValueError('Role canonical digest differs')
            if records != [json.loads(line) for line in (self.root/f'subsets/{role}.jsonl').read_text().splitlines()]:
                raise ValueError('Role JSONL differs')
            if len(records) != len(self.membership[role]):
                raise ValueError('Membership length differs')
            indices = []
            for record, member in zip(records, self.membership[role]):
                pid = record['pair_id']
                i, reference = by_id[pid]
                if record != reference or member != dict(pair_id=pid, parent_group=self.parent_groups[pid], parent_split='train', parent_plan_index=i):
                    raise ValueError('Role provenance/membership differs')
                if self.groups[pid] != self.parent_groups[pid]:
                    raise ValueError('Group mapping conflict')
                indices.append(i)
            if indices != sorted(indices):
                raise ValueError('Changed parent plan order')
            role_ids = {r['pair_id'] for r in records}
            selected |= role_ids
            # Whole groups, including raw duplicates, retained.
            chosen_groups = {self.groups[pid] for pid in role_ids}
            if role_ids != {r['pair_id'] for r in self.parent_plan['train'] if self.parent_groups[r['pair_id']] in chosen_groups}:
                raise ValueError('Partial parent group')
            if role != 'module_train':
                instances = self.instances[role]
                if [r['pair_id'] for r in instances] != [r['pair_id'] for r in records]:
                    raise ValueError('Saved evaluation instance identity/order conflict')
                for inst in instances:
                    a = np.asarray(inst['A_forward'], dtype=np.float64)
                    if a.shape != (2, 3) or not np.isfinite(a).all() or np.linalg.matrix_rank(a[:, :2]) < 2:
                        raise ValueError('Invalid saved evaluation matrix')
                    if inst['parent_group'] != self.groups[inst['pair_id']] or inst['parent_record_index'] != by_id[inst['pair_id']][0]:
                        raise ValueError('Matrix provenance conflict')
        unused = set(read(self.root/'subsets/unused_original_train.json')['pairs'])
        if len(unused) != 6052 or selected & unused or selected | unused != set(by_id):
            raise ValueError('Unused partition conflict')
        train = {r['pair_id']: r for r in self.roles['module_train']}
        if len(self.engineering) != 8 or len({r['pair_id'] for r in self.engineering}) != 8 or any(train.get(r['pair_id']) != r for r in self.engineering):
            raise ValueError('Engineering8 must be the saved v3 train8')
        self.hashes = dict(index)

    def saved_instance(self, role, pair_id):
        if role not in ('module_val', 'module_test'):
            raise ValueError('Only saved evaluation instances; no redraw')
        return next(r for r in self.instances[role] if r['pair_id'] == pair_id)


class RoleAccess:
    """Path capability bound to sidecar role, never to original split=train."""
    def __init__(self, dataset_root, roles, engineering, permissions=Permissions()):
        self.root = Path(dataset_root).resolve()
        self.roles = roles
        self.permissions = permissions
        self.engineering = {r['pair_id'] for r in engineering}
        self.records = {r['pair_id']: (role, r) for role, rows in roles.items() for r in rows}

    def paths(self, action, pair_id):
        self.permissions.require(action)
        role, record = self.records.get(pair_id, (None, None))
        expected = {'training': 'module_train', 'fit_statistics': 'module_train', 'calibration': 'module_train',
                    'engineering_zero': 'module_train', 'module_val': 'module_val', 'module_test': 'module_test'}.get(action)
        if expected is None or role != expected or (action == 'engineering_zero' and pair_id not in self.engineering):
            raise PermissionError('Pair outside role/action whitelist: '+pair_id)
        paths = [(self.root/record[side+'_path']).resolve() for side in ['optical', 'sar']]
        if any(not p.is_relative_to(self.root) for p in paths):
            raise PermissionError('Path escapes dataset root')
        return tuple(paths)

    def check_path(self, action, pair_id, path):
        if Path(path).resolve() not in self.paths(action, pair_id):
            raise PermissionError('Cross-role or unused image path denied')


class ParentStream:
    """Metadata-only8044 shuffle, THEN filter, THEN microbatch; two epochs."""
    def __init__(self, parent_records, train_ids, seed=20261204, epochs=2):
        self.records = parent_records
        self.train_ids = set(train_ids)
        if len({r['pair_id'] for r in parent_records}) != len(parent_records) or not self.train_ids <= {r['pair_id'] for r in parent_records}:
            raise ValueError('Invalid parent/member identity')
        self.seed, self.epochs = seed, epochs
        self.epoch = self.position = self.presentations = 0
        self.identity = canonical(dict(parent=parent_records, members=sorted(self.train_ids), seed=seed, epochs=epochs))
        self._order_epoch, self._order = None, None

    def order(self):
        import torch
        if self._order_epoch != self.epoch:
            self._order = torch.randperm(len(self.records), generator=torch.Generator().manual_seed(self.seed+self.epoch)).tolist()
            self._order_epoch = self.epoch
        return self._order

    def next_microbatch(self, size=2):
        if size < 1:
            raise ValueError('Positive microbatch size required')
        result = []
        if self.epoch >= self.epochs:
            return result
        n = len(self.records)
        while self.position < n and len(result) < size:
            pos = self.position
            index = self.order()[pos]
            self.position += 1
            r = self.records[index]
            if r['pair_id'] in self.train_ids:
                token = self.epoch*n+pos
                result.append(dict(pair_id=r['pair_id'], parent_plan_index=index, epoch=self.epoch,
                                   parent_position=pos, presentation_token=token))
                self.presentations += 1
        # End epochs explicitly so tail accumulation cannot cross a validation boundary.
        return result

    def finish_epoch(self):
        if self.position != len(self.records):
            raise ValueError('Cannot finish an unconsumed parent sequence')
        self.epoch += 1
        self.position = 0

    def state_dict(self):
        return dict(identity=self.identity, epoch=self.epoch, full_parent_cursor=self.position,
                    filtered_presentations=self.presentations)

    def load_state_dict(self, state):
        if state['identity'] != self.identity:
            raise ValueError('Parent stream identity changed')
        epoch, pos = state['epoch'], state['full_parent_cursor']
        if not 0 <= epoch <= self.epochs or not 0 <= pos <= len(self.records) or (epoch == self.epochs and pos != 0):
            raise ValueError('Invalid parent cursor')
        self.epoch = epoch
        self._order_epoch = None
        count = epoch*len(self.train_ids)
        if epoch < self.epochs:
            count += sum(self.records[i]['pair_id'] in self.train_ids for i in self.order()[:pos])
        if count != state['filtered_presentations']:
            raise ValueError('Presentation count/cursor conflict')
        self.position, self.presentations = pos, count


def draw_training_affine(pair_id, presentation_token, seed=20261204):
    from .os8044_reference.geomcore.geometry import affine_from_parameters
    token = f'{seed}/{pair_id}/{presentation_token}/OS8044-online-v1'
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], 'little'))
    angle = rng.uniform(-10, 10)
    scale = rng.uniform(.9, 1.1)
    shift = rng.uniform(-16, 16, size=2)
    shear = np.tan(np.deg2rad(rng.uniform(-5, 5, size=2)))
    return affine_from_parameters(256, 256, angle, (scale, scale), shear, shift)


def require_real_execution(config, action):
    if config.get('track') != 'strict_module_holdout' or not config.get('strict_initialization_admitted', False):
        raise PermissionError('Strict initialization is blocked; no diagnostic fallback')
    if not config.get('configuration_locked', False) or not config.get('permissions', {}).get(action, False):
        raise PermissionError('Configuration and execution permission required: '+action)
