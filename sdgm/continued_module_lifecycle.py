"""Explicitly authorized epochs3/4 extension; original two-epoch guards unchanged."""
import copy
import math

from .module_lifecycle import SelectionState
from .module_protocol import ParentStream


class FourEpochSelection(SelectionState):
    def observe_epoch(self, epoch, checkpoint_sha, sr5, *, pairs, complete):
        if self.frozen is not None or self.test_consumed or epoch != self.completed_epochs+1 or epoch not in [3, 4]:
            raise ValueError('Continuation permits only the next epoch3/4 observation')
        if pairs != 176 or not complete or not math.isfinite(sr5) or not 0 <= sr5 <= 1:
            raise ValueError('Complete fixed176 validation required')
        record = dict(epoch=epoch, checkpoint_sha=checkpoint_sha, SR5=sr5)
        self.observations.append(record)
        self.completed_epochs = epoch
        if self.best is None or sr5 > self.best['SR5']:
            self.best = copy.deepcopy(record)

    def freeze(self, **kwargs):
        raise PermissionError('No module_test authorization in continuation')

    def consume_test(self, *args, **kwargs):
        raise PermissionError('No module_test authorization in continuation')


def extend_parent_stream(parent_records, members, saved_state):
    """Validate the old bound identity, then change ONLY the authorized horizon.

    The old identity hashed epochs=2, so an explicit recorded migration is needed;
    epoch/position/presentation counters and seed remain the same.
    """
    old = ParentStream(parent_records, members, epochs=2)
    old.load_state_dict(saved_state)
    if old.epoch != 2 or old.position != 0 or old.presentations != 2*len(members):
        raise ValueError('Continuation requires the complete epoch2 endpoint')
    new = ParentStream(parent_records, members, epochs=4)
    migrated = dict(saved_state, identity=new.identity)
    new.load_state_dict(migrated)
    return new, dict(old_identity=old.identity, new_identity=new.identity,
        old_horizon=2, new_horizon=4, epoch=new.epoch, full_parent_cursor=new.position,
        filtered_presentations=new.presentations, schedule_changed=False,
        seed=new.seed, token='epoch_zero_based *8044 + full_parent_position_zero_based')
