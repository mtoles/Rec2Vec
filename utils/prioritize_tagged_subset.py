"""Prioritize the smaller sweep and preserve trained full-data checkpoints."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from utils.repair_tagged_benchmark import archive_partial_attempts, prepare_safe_full_plan, recover_validations
from utils.sequence_tagged_benchmarks import direct_children, process_identity, same_process
from utils.synthetic_attribute_protocol import ROOT, digest, read, write


def update(work, full_work, phase, **fields):
    status = dict(phase=phase, **fields)
    write(work / 'status.json', status)
    write(full_work / 'queued_priority.json', dict(status, queue=str(work)))
    print(status, flush=True)


def run(full_work, small_work, work, pid):
    if work.exists():
        raise FileExistsError(work)
    full, small = read(full_work / 'plan.json'), read(small_work / 'plan.json')
    if full['cells'] != small['cells'] or full['seeds'] != small['seeds']:
        raise ValueError('The two sweeps must retain the same grid and seeds')
    identity = process_identity(pid)
    if identity is None:
        raise ValueError('Original full-data coordinator is missing')
    arguments = Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
    if 'utils.run_tagged_benchmark' not in arguments:
        raise ValueError('PID is not the full-data coordinator')
    os.kill(pid, signal.SIGSTOP)
    jobs = [process_identity(child) for child in direct_children(pid)]
    profile = read(small_work / 'memory_profile.json')
    slots = profile['recommended_per_gpu']
    if not 1 <= slots <= 4:
        raise ValueError('Invalid measured concurrency')
    work.mkdir(parents=True)
    write(work / 'plan.json', {'full_work': str(full_work), 'small_work': str(small_work),
                              'coordinator': identity, 'current_processes': jobs,
                              'small_workers_per_gpu': slots, 'full_workers_per_gpu': 3,
                              'memory_profile_sha256': digest(small_work / 'memory_profile.json'),
                              'code_sha256': digest(__file__),
                              'dependency_source_sha256': {name: digest(ROOT / 'utils' / name) for name in
                                  ('repair_tagged_benchmark.py', 'recover_tagged_validation.py',
                                   'run_tagged_benchmark.py', 'tagged_benchmark_training.py')},
                              'priority': 'Drain existing full-data children; complete the 10% sweep; recover full-data validation; finish the full sweep. No fallback to full-data work on smaller-sweep failure.'})
    while True:
        released = 0
        for job in jobs:
            current = process_identity(job['pid'])
            if current is None or current['start_ticks'] != job['start_ticks'] or current['state'] == 'Z':
                released += 1
        update(work, full_work, 'draining_current_models', exited=released, total=len(jobs))
        if released == len(jobs):
            break
        time.sleep(30)
    if not same_process(identity):
        raise ValueError('The original coordinator changed while draining')
    os.kill(pid, signal.SIGKILL)
    update(work, full_work, 'small_sweep_running', workers=8 * slots, small_work=str(small_work))
    command = [sys.executable, '-B', '-u', '-m', 'utils.run_tagged_benchmark', '--run',
               '--dataset', small['dataset'], '--work', str(small_work), '--per-gpu', str(slots)]
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode:
        oom = any('OutOfMemoryError' in path.read_text() for path in (small_work / 'jobs').glob('*.log'))
        if not oom:
            update(work, full_work, 'small_sweep_failed_priority_retained', exit_code=result.returncode)
            raise RuntimeError('The 10% sweep failed. Full-data work remains waiting.')
        update(work, full_work, 'small_sweep_memory_retry', original_exit_code=result.returncode, workers=24)
        archive_partial_attempts(small_work, small['configs'])
        recover_validations(small_work, small['configs'])
        command[-1] = '3'
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode:
            update(work, full_work, 'small_sweep_failed_priority_retained', exit_code=result.returncode)
            raise RuntimeError('The 10% retry failed. Full-data work remains waiting.')
    if not (small_work / 'complete.json').exists():
        raise ValueError('The smaller sweep did not finish selected test evaluations')
    update(work, full_work, 'recovering_full_validation', small_sweep_complete=True)
    repaired = prepare_safe_full_plan(full_work)
    recover_validations(full_work, repaired['configs'], source=repaired['evaluation_source'])
    update(work, full_work, 'full_sweep_resumed', small_sweep_complete=True, workers=24)
    command = [sys.executable, '-B', '-u', '-m', 'utils.run_tagged_benchmark', '--run',
               '--dataset', repaired['dataset'], '--work', str(full_work), '--per-gpu', '3']
    subprocess.run(command, cwd=ROOT, check=True)
    write(work / 'complete.json', {'small_complete_sha256': digest(small_work / 'complete.json'),
                                   'full_complete_sha256': digest(full_work / 'complete.json')})
    update(work, full_work, 'complete', small_sweep_complete=True, full_sweep_complete=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-work', type=Path, required=True)
    parser.add_argument('--small-work', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--coordinator-pid', type=int, required=True)
    args = parser.parse_args()
    run(args.full_work.resolve(), args.small_work.resolve(), args.work.resolve(), args.coordinator_pid)


if __name__ == '__main__':
    main()
