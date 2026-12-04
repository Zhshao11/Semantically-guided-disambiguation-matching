"""No-execution interfaces for finite presentation budgets, selection and resume."""
from dataclasses import dataclass, field
import copy
import math

from .module_protocol import canonical, Permissions


@dataclass
class AccumulationLedger:
    """Proposed 2x2 microbatch contract, never tops up skipped supervision.

    Mean each microbatch's native reduced loss with weight1/2; ineligible
    microbatches contribute zero. One update per supervised two-microbatch
    window. No extra samples. End-epoch short window uses its actual size.
    """
    accumulation: int = 2
    microbatches_seen: int = 0
    presentations: int = 0
    accumulation_position: int = 0
    supervised_microbatches: int = 0
    actual_updates: int = 0
    natural_skipped_windows: int = 0

    def observe(self, samples, has_supervision, finite_loss=True, finite_gradients=True):
        if not finite_loss or not finite_gradients:
            raise FloatingPointError('Stop on nonfinite; do not silently skip or change precision')
        if samples < 1 or samples > 2:
            raise ValueError('Proposed microbatch2, no dropped tail')
        self.microbatches_seen += 1
        self.presentations += samples
        self.accumulation_position += 1
        self.supervised_microbatches += bool(has_supervision)
        if self.accumulation_position == self.accumulation:
            return self.flush()
        return None

    def flush(self):
        if self.accumulation_position == 0:
            return None
        update = self.supervised_microbatches > 0
        self.actual_updates += update
        self.natural_skipped_windows += not update
        self.accumulation_position = self.supervised_microbatches = 0
        return 'update' if update else 'natural_skip'


@dataclass
class SelectionState:
    """Two mandatory epoch-end val passes; earlier wins exact ties."""
    completed_epochs: int = 0
    observations: list = field(default_factory=list)
    best: dict | None = None
    frozen: dict | None = None
    test_consumed: bool = False

    def observe_epoch(self, epoch, checkpoint_sha, sr5, *, pairs, complete):
        if self.frozen is not None or epoch != self.completed_epochs+1 or epoch not in [1, 2]:
            raise ValueError('Exactly epochs1,2; cannot extend or select on test')
        if pairs != 176 or not complete or not math.isfinite(sr5) or not 0 <= sr5 <= 1:
            raise ValueError('Complete fixed176 val output required for selection')
        observation = dict(epoch=epoch, checkpoint_sha=checkpoint_sha, SR5=sr5)
        self.observations.append(observation)
        self.completed_epochs = epoch
        if self.best is None or sr5 > self.best['SR5']:
            self.best = copy.deepcopy(observation)

    def freeze(self, *, method_sha, thresholds_sha, budget_sha, deployment_sha):
        if self.completed_epochs != 2 or self.best is None or len(self.observations) != 2 or self.frozen is not None:
            raise PermissionError('Complete two epochs and fixed val selection before freezing')
        identity = dict(checkpoint_sha=self.best['checkpoint_sha'], method_sha=method_sha,
                        thresholds_sha=thresholds_sha, budget_sha=budget_sha, deployment_sha=deployment_sha)
        if not all(identity.values()):
            raise ValueError('All deployment identities required')
        self.frozen = identity
        return copy.deepcopy(identity)

    def consume_test(self, identity, permissions=Permissions()):
        permissions.require('module_test')
        if self.frozen is None or identity != self.frozen or self.test_consumed:
            raise PermissionError('One fixed-checkpoint module_test only after frozen selection')
        # Consume before execution: a partial/failed attempt cannot silently retry.
        self.test_consumed = True

    def state_dict(self):
        return copy.deepcopy(vars(self))


REQUIRED_RESUME = {'model', 'optimizer', 'scheduler', 'rng_python', 'rng_numpy', 'rng_torch_cpu', 'rng_torch_cuda',
    'rng_new_module', 'parent_stream', 'filtered_presentations', 'accumulation_position', 'accumulated_gradients',
    'supervised_microbatches_in_window', 'actual_updates', 'natural_skipped_windows', 'microbatches_seen',
    'selection', 'modes', 'frozen_state_hashes', 'identity'}


def make_resume_snapshot(parts, expected_identity, stream, ledger):
    """Caller supplies states; this never creates optimizer or loads weights."""
    if set(parts) < REQUIRED_RESUME or REQUIRED_RESUME-set(parts):
        raise ValueError('Missing resume fields: '+str(sorted(REQUIRED_RESUME-set(parts))))
    if parts['identity'] != expected_identity:
        raise ValueError('Checkpoint code/config/data/init/deployment identity differs')
    if parts['parent_stream'] != stream.state_dict() or parts['filtered_presentations'] != stream.presentations:
        raise ValueError('Full parent cursor and presentation counts must agree')
    for key in ['accumulation_position', 'actual_updates', 'natural_skipped_windows', 'microbatches_seen']:
        if parts[key] != getattr(ledger, key):
            raise ValueError('Accumulation/update ledger differs: '+key)
    if parts['supervised_microbatches_in_window'] != ledger.supervised_microbatches:
        raise ValueError('Supervision accumulation differs')
    if ledger.accumulation_position and parts['accumulated_gradients'] is None:
        raise ValueError('Interrupted accumulation requires saved gradient tensors')
    return copy.deepcopy(parts)


def validate_resume(snapshot, expected_identity, stream, ledger):
    if REQUIRED_RESUME-set(snapshot) or snapshot['identity'] != expected_identity:
        raise ValueError('Unusable or mismatched resume snapshot')
    stream.load_state_dict(snapshot['parent_stream'])
    for key in ['accumulation_position', 'actual_updates', 'natural_skipped_windows', 'microbatches_seen']:
        setattr(ledger, key, snapshot[key])
    ledger.presentations = snapshot['filtered_presentations']
    ledger.supervised_microbatches = snapshot['supervised_microbatches_in_window']
    return make_resume_snapshot(snapshot, expected_identity, stream, ledger)


def validate_shared_initialization(method_manifests):
    """Metadata admission only; absence/unknown is not zero exposure."""
    if set(method_manifests) != {'B0', 'B1', 'B2', 'B3'}:
        raise ValueError('Four independent initialization manifests required')
    common = set()
    required = {'encoder', 'descriptors', 'candidate_generator', 'K4H1', 'SAR_adapter', 'locator',
                'teacher', 'prototypes_and_normalization', 'calibration'}
    for method, manifest in method_manifests.items():
        components = manifest.get('components', {})
        if not required <= components.keys() or not manifest.get('common_state_sha256'):
            raise PermissionError('Incomplete initialization lineage')
        common.add(manifest['common_state_sha256'])
        for component in components.values():
            if component.get('strict_admitted') is not True or component.get('unknowns') or not component.get('lineage_complete'):
                raise PermissionError('Exposed or unknown initialization dependency')
            for role in ['module_val', 'module_test']:
                exposure = component.get('exposures', {}).get(role)
                if not isinstance(exposure, dict) or not {'direct', 'inherited', 'statistics', 'calibration', 'selection'} <= exposure.keys():
                    raise PermissionError('Missing inherited exposure evidence')
                if any(value != 0 for value in exposure.values()):
                    raise PermissionError('Held-out exposure is not zero')
    if len(common) != 1:
        raise ValueError('Public initial states must match across all four methods')
    return dict(admitted=True, common_state_sha256=next(iter(common)), weights_loaded=False)
