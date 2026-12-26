"""Drain active full-data jobs, run the smaller sweep, then resume full-data jobs."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from utils.synthetic_attribute_protocol import ROOT, digest, read, write


def process_identity(pid):
    path = Path(f'/proc/{pid}/stat')
    if not path.exists():
        return None
    fields = path.read_text().rsplit(') ', 1)[1].split()
    return {'pid': pid, 'state': fields[0], 'parent': int(fields[1]), 'start_ticks': int(fields[19])}


def same_process(identity):
    current = process_identity(identity['pid'])
    return current is not None and current['start_ticks'] == identity['start_ticks']


def direct_children(pid):
    output = subprocess.check_output(['ps', '-eo', 'pid=,ppid='], text=True)
    return sorted(int(child) for child, parent in (line.split() for line in output.splitlines()) if int(parent) == pid)


def active_jobs(pid, full_work):
    jobs = []
    for child in direct_children(pid):
        arguments = Path(f'/proc/{child}/cmdline').read_bytes().decode().split('\0')
        if 'utils.tagged_benchmark_training' not in arguments:
            raise ValueError(f'Unexpected coordinator child: {child}')
        path = Path(arguments[arguments.index('--config') + 1])
        if path.parent != full_work / 'configs':
            raise ValueError('Coordinator is running a different experiment')
        jobs.append({'config': str(path), 'config_sha256': digest(path), 'process': process_identity(child)})
    if not jobs:
        raise ValueError('No active training jobs to drain')
    return jobs


def resume(identity, work, small_work):
    if not same_process(identity):
        raise ValueError('Full-data coordinator exited or its PID was reused')
    os.kill(identity['pid'], signal.SIGCONT)
    write(work / 'status.json', {'phase': 'full_data_resumed', 'small_sweep_complete': (small_work / 'complete.json').exists()})
    print('Full-data coordinator resumed.', flush=True)


def run(full_work, small_work, work, pid, per_gpu):
    if work.exists():
        raise FileExistsError(work)
    full, small = read(full_work / 'plan.json'), read(small_work / 'plan.json')
    if full['cells'] != small['cells'] or full['seeds'] != small['seeds']:
        raise ValueError('Full and smaller experiments must have identical methods, grids and seeds')
    arguments = Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
    if 'utils.run_tagged_benchmark' not in arguments or '--run' not in arguments:
        raise ValueError('PID is not the running benchmark coordinator')
    identity = process_identity(pid)
    jobs = active_jobs(pid, full_work)
    work.mkdir(parents=True)
    plan = {'full_work': str(full_work), 'small_work': str(small_work), 'coordinator': identity,
            'active_jobs': jobs, 'full_plan_sha256': digest(full_work / 'plan.json'),
            'small_plan_sha256': digest(small_work / 'plan.json'), 'code_sha256': digest(__file__),
            'order': ['Finish current full-data models', 'Complete smaller-data sweep and evaluation',
                      'Resume remaining full-data models and evaluation'], 'per_gpu': per_gpu}
    write(work / 'plan.json', plan)
    with ExitStack() as cleanup:
        cleanup.callback(resume, identity, work, small_work)
        os.kill(pid, signal.SIGSTOP)
        deadline = time.monotonic() + 5
        while process_identity(pid)['state'] not in ('T', 't') and time.monotonic() < deadline:
            time.sleep(.01)
        if process_identity(pid)['state'] not in ('T', 't'):
            raise RuntimeError('Coordinator did not enter the held state')
        if direct_children(pid) != sorted(job['process']['pid'] for job in jobs):
            raise ValueError('Coordinator advanced during registration; rerun after reviewing its jobs')
        print(f'Coordinator held. Its {len(jobs)} training children continue.', flush=True)
        while True:
            completed = 0
            released = True
            for job in jobs:
                config = read(job['config'])
                marker = Path(config['output']) / 'complete.json'
                state = process_identity(job['process']['pid'])
                if marker.exists():
                    if read(marker)['config_sha256'] != job['config_sha256']:
                        raise ValueError('Active model configuration changed')
                    completed += 1
                elif state is None or state['state'] == 'Z':
                    raise RuntimeError(f'Active model failed; inspect {full_work}/jobs')
                released = released and (state is None or state['state'] == 'Z')
            write(work / 'status.json', {'phase': 'draining_current_models', 'complete': completed, 'total': len(jobs)})
            print(f'Current full-data models complete: {completed}/{len(jobs)}', flush=True)
            if completed == len(jobs) and released:
                break
            time.sleep(30)
        write(work / 'status.json', {'phase': 'small_sweep_running', 'work': str(small_work)})
        small_dataset = read(small_work / 'plan.json')['dataset']
        subprocess.run([sys.executable, '-B', '-u', '-m', 'utils.run_tagged_benchmark', '--run',
                        '--dataset', small_dataset, '--work', str(small_work), '--per-gpu', str(per_gpu)],
                       cwd=ROOT, check=True)
        if not (small_work / 'complete.json').exists():
            raise ValueError('Smaller experiment did not finish its selected test evaluations')
    while not (full_work / 'complete.json').exists():
        if not same_process(identity):
            raise RuntimeError('Full-data coordinator exited before completing the experiment')
        time.sleep(30)
    write(work / 'complete.json', {'small_complete_sha256': digest(small_work / 'complete.json'),
                                   'full_complete_sha256': digest(full_work / 'complete.json')})
    write(work / 'status.json', {'phase': 'complete'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-work', type=Path, required=True)
    parser.add_argument('--small-work', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--coordinator-pid', type=int, required=True)
    parser.add_argument('--per-gpu', type=int, default=3)
    args = parser.parse_args()
    run(args.full_work.resolve(), args.small_work.resolve(), args.work.resolve(), args.coordinator_pid, args.per_gpu)


if __name__ == '__main__':
    main()
