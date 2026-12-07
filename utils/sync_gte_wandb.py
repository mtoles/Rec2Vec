"""Sync completed GTE runs and compare remote losses with local records."""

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


def sync(output, work):
    metadata = json.loads((output / 'wandb.json').read_text())
    folders = list((output / 'wandb').glob('offline-run-*'))
    if len(folders) != 1:
        raise ValueError(f'Expected one offline run: {output}')
    with (output / 'wandb_sync.log').open('w') as handle:
        result = subprocess.run([str(Path(sys.executable).parent / 'wandb'), 'sync', str(folders[0])],
                                cwd=work, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'W&B sync failed: {output / "wandb_sync.log"}')
    local = [json.loads(line) for line in (output / 'training.jsonl').read_text().splitlines()]
    keys = ['train/step', 'train/loss', 'train/infonce_loss']
    remote = []
    path = f'mattslab/Rec2Vec/{metadata["id"]}'
    for attempt in range(12):
        remote = wandb.Api(timeout=60).run(path).history(keys=keys, samples=1000, pandas=False)
        if len(remote) == len(local):
            break
        if attempt < 11:
            time.sleep(5)
    if len(remote) != len(local):
        raise ValueError(f'W&B history size differs: {path}: {len(remote)} versus {len(local)}')
    for expected, actual in zip(local, sorted(remote, key=lambda row: row['train/step'])):
        for key in keys:
            if not math.isclose(expected[key], actual[key], rel_tol=1e-7, abs_tol=1e-8):
                raise ValueError(f'W&B differs at step {expected["train/step"]}: {key}')
    report = {'url': f'https://wandb.ai/{path}', 'verified_steps': len(local),
              'keys': keys, 'local_and_remote_match': True}
    write_json(output / 'verified_wandb.json', report)
    print(json.dumps({'event': 'verified', 'name': output.name, **report}), flush=True)


def isolated_sync(output, work):
    with (output / 'wandb_verify.log').open('w') as handle:
        result = subprocess.run([sys.executable, '-B', '-u', '-m', 'utils.sync_gte_wandb',
                                '--work', str(work), '--output', str(output)],
                                cwd=Path(__file__).resolve().parents[1],
                                stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'Isolated W&B verification failed: {output / "wandb_verify.log"}')
    print(json.dumps({'event': 'verified', 'name': output.name}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    if args.output is not None:
        sync(args.output.resolve(), work)
        return
    models = work.parents[2] / 'models' / work.name
    while True:
        completed = sorted(path.parent for path in models.glob('*/complete.json'))
        pending = [output for output in completed if not (output / 'verified_wandb.json').exists()]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            tasks = [pool.submit(isolated_sync, output, work) for output in pending]
            for task in tasks:
                task.result()
        verified = sum((output / 'verified_wandb.json').exists() for output in completed)
        write_json(work / 'wandb_status.json', {'completed_runs': len(completed), 'verified_runs': verified})
        if (work / 'complete.json').exists() and verified == len(completed):
            return
        time.sleep(15)


if __name__ == '__main__':
    main()
