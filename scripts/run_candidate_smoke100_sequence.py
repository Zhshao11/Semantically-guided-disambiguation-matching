"""Run the four explicitly authorized bounded smokes once, in fresh processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.smoke_candidate_mechanisms_100 import admission, read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--source-manifest', required=True)
    parser.add_argument('--execution-commit', required=True)
    args = parser.parse_args()
    auth, cfg, manifest = admission(args)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=False)
    write(root/'authorization.json', auth)
    write(root/'execution_source.json', manifest)
    events, receipts = [], {}
    try:
        for method in auth['method_order']:
            receipts[method] = {}
            for phase in ['main', 'recovery']:
                command = [sys.executable, '-u', '-m', 'scripts.smoke_candidate_mechanisms_100',
                    '--method', method, '--phase', phase, '--root', str(root),
                    '--source-manifest', args.source_manifest, '--execution-commit', args.execution_commit]
                event = dict(method=method, phase=phase, command=command, start_unix=time.time())
                events.append(event)
                with (root/(method+'_'+phase+'.log')).open('w') as log:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
                    event['pid'] = process.pid
                    write(root/'process_ledger.json', events)
                    event['returncode'] = process.wait()
                event['finish_unix'] = time.time()
                write(root/'process_ledger.json', events)
                if event['returncode'] != 0:
                    raise RuntimeError(method+'/'+phase+' failed; stop without retry')
                receipt = read(root/method/phase/'receipt.json')
                receipts[method][phase] = receipt
                assert receipt['status'] == 'completed_and_stopped', method+'/'+phase+' incomplete'
                if phase == 'recovery':
                    assert read(root/method/phase/'recovery_comparison.json')['passed']
                print(json.dumps(dict(method=method, phase=phase, counts=receipt['counts'], status=receipt['status'])), flush=True)
        keys = ['main_loops', 'main_actual_updates', 'main_natural_skips', 'artificial_probe_actual_updates',
                'recovery_extra_loops', 'recovery_extra_actual_updates', 'recovery_extra_natural_skips']
        total = {k: sum(r['counts'][k] for phases in receipts.values() for r in phases.values()) for k in keys}
        assert total['main_actual_updates'] == 400 and total['recovery_extra_actual_updates'] == 8
        assert total['artificial_probe_actual_updates'] == 0
        write(root/'sequence_receipt.json', dict(status='completed_and_stopped', execution_commit=args.execution_commit,
            configuration_base_commit=auth['configuration_base_commit'], configuration_locked=True,
            smoke_execution_authorized=True, formal_training_authorized=False, totals=total, methods=receipts,
            no_more_updates=True, no_formal_training=True))
    except BaseException as exc:
        write(root/'sequence_failure.json', dict(error=repr(exc), events=events, completed_receipts=receipts,
            action='stopped; no automatic retry or additional updates'))
        raise


if __name__ == '__main__':
    main()
