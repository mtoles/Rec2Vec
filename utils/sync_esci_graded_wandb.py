"""Upload completed runs with legacy sync and verify every logged loss."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import wandb

from utils.train_multiconir import write_json


def verify(output, work):
    folders = list((output / 'wandb').glob('offline-run-*'))
    if len(folders) != 1:
        raise ValueError('Expected one offline W&B run')
    with (output / 'wandb_sync.log').open('w') as handle:
        result = subprocess.run([str(Path(sys.executable).parent / 'wandb'), 'sync', '--legacy', str(folders[0])],
                                cwd=work, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'W&B upload failed: {output}')
    metadata = json.loads((output / 'wandb.json').read_text())
    run_path = 'mattslab/Rec2Vec/' + metadata['id']
    local = [json.loads(line) for line in (output / 'training.jsonl').read_text().splitlines()]
    keys = ['train/step', 'train/loss', 'train/infonce_loss']
    remote = []
    for attempt in range(12):
        remote = list(wandb.Api(timeout=60).run(run_path).scan_history(keys=keys, page_size=1000))
        if len(remote) == len(local):
            break
        if attempt < 11:
            time.sleep(5)
    if len(remote) != len(local):
        raise ValueError(f'W&B history size differs: {run_path}: {len(remote)} versus {len(local)}')
    for expected, actual in zip(local, sorted(remote, key=lambda r: r['train/step'])):
        for key in keys:
            if not math.isclose(expected[key], actual[key], rel_tol=1e-7, abs_tol=1e-8):
                raise ValueError(f'W&B loss mismatch: {run_path}: {key}')
    write_json(output / 'verified_wandb.json', {'url': 'https://wandb.ai/' + run_path,
               'verified_steps': len(local), 'local_and_remote_match': True, 'keys': keys})
    print(json.dumps({'verified': output.name, 'steps': len(local)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--expected-runs', type=int, default=6)
    args = parser.parse_args()
    work = args.work.resolve()
    models = work.parents[2] / 'models' / work.name
    while True:
        completed = sorted(path.parent for path in models.glob('*/complete.json'))
        pending = [output for output in completed if not (output / 'verified_wandb.json').exists()]
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks = [pool.submit(verify, output, work) for output in pending]
            for task in tasks:
                task.result()
        verified = sum((output / 'verified_wandb.json').exists() for output in completed)
        write_json(work / 'wandb_status.json', {'completed_runs': len(completed), 'verified_runs': verified})
        if (work / 'complete.json').exists() and verified == len(completed) == args.expected_runs:
            return
        time.sleep(10)


if __name__ == '__main__':
    main()
