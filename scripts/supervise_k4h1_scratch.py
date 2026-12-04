"""Sequential authorized scratch full->module jobs; never terminate other jobs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from sdgm.os8044_reference.io import atomic_json


def gpu(exclusive=False):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    candidates=[]
    for line in rows.splitlines():
        index,uuid,free,util=[p.strip() for p in line.split(',')]
        processes=subprocess.check_output(['nvidia-smi','-i',index,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
        eligible=(not processes and int(free)>27000) if exclusive else int(free)>18000 and int(util)<70
        if eligible:candidates.append((int(free),-int(util),index,uuid))
    return max(candidates)[2:] if candidates else None


def main():
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');a=p.parse_args()
    root=Path('runs');root.mkdir(exist_ok=True)
    state=dict(supervisor_pid=os.getpid(),sequence=['full','module'],started_unix=time.time())
    def update(**kw):state.update(kw,updated_unix=time.time());atomic_json(root/'pipeline.json',state)
    def execute(track,phase,device,extra=None):
        index,uuid=device
        command=[sys.executable,'-u','-m','scripts.run_k4h1_scratch','--config',f'configs/k4h1_scratch_{track}_20261204.json','--phase',phase]+(extra or [])
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=index,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONPATH='.')
        logfile=root/f'{track}_{phase}.log'
        with logfile.open('a') as stream:
            process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=env,stdin=subprocess.DEVNULL)
            update(track=track,phase=phase,child_pid=process.pid,physical_GPU=index,GPU_uuid=uuid,log=str(logfile))
            result=process.wait()
        if result:raise RuntimeError(f'{track}/{phase} exit{result}; inspect {logfile}; no implicit restart')
    try:
        for track in ['full','module']:
            output=root/track
            if (output/'run_complete.json').exists():continue
            device=None
            while device is None:
                device=gpu()
                if device is None:update(track=track,phase='waiting_training_GPU',child_pid=None);time.sleep(30)
            if not (root/f'{track}_preflight'/'receipt.json').exists():execute(track,'preflight',device)
            if not (output/'training_finished.json').exists():execute(track,'train',device,['--resume'] if a.resume and (output/'last.pt').exists() else [])
            if not (output/'final/test_summary.json').exists():execute(track,'test',device)
            cfg=json.loads(Path(f'configs/k4h1_scratch_{track}_20261204.json').read_text())
            if cfg['resources']['enabled']:
                exclusive=None
                while exclusive is None:
                    exclusive=gpu(exclusive=True)
                    if exclusive is None:update(track=track,phase='waiting_exclusive_timing_GPU',child_pid=None);time.sleep(30)
                execute(track,'timing',exclusive)
            else:execute(track,'timing',device)
            atomic_json(output/'run_complete.json',dict(status='complete',completed_unix=time.time(),track=track,training_test_timing_as_configured=True))
        update(phase='completed',child_pid=None)
    except BaseException as exc:
        update(phase='failed',error=repr(exc),traceback=traceback.format_exc());raise


if __name__=='__main__':main()
