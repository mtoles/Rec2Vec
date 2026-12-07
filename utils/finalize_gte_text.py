"""Mark the GTE experiment finished after reports and remote loss checks pass."""

import argparse
import json
from pathlib import Path
import time

from utils.train_multiconir import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    execution = json.loads((work / 'execution.json').read_text())
    models = Path(json.loads(Path(execution['configs'][0]).read_text())['output']).parent
    while True:
        marker = work / 'complete.json'
        if marker.exists():
            complete = json.loads(marker.read_text())
            outputs = [path.parent for path in models.glob('*/complete.json')]
            verified = [output for output in outputs if (output / 'verified_wandb.json').exists()]
            if 'report_complete' in complete and complete['report_complete'] and len(verified) == complete['trained']:
                break
        time.sleep(15)
    audit = json.loads((work / 'training_audit.json').read_text())
    if len(outputs) != complete['trained'] or audit['runs'] != complete['trained']:
        raise ValueError('Final model counts differ')
    records, ids = 0, []
    for output in verified:
        report = json.loads((output / 'verified_wandb.json').read_text())
        if not report['local_and_remote_match'] or report['verified_steps'] != 273:
            raise ValueError('A remote loss check is incomplete')
        records += report['verified_steps']
        ids.append(json.loads((output / 'wandb.json').read_text())['id'])
    if len(set(ids)) != len(ids) or records != audit['optimizer_step_records']:
        raise ValueError('W&B IDs or loss-record counts differ')
    write_json(marker, {**complete, 'wandb_sync_pending': False,
               'wandb_verified_runs': len(verified), 'verified_remote_loss_records': records})
    write_json(work / 'status.json', {'status': 'complete', 'trained': complete['trained'],
               'tested': complete['tested'], 'report_complete': True, 'wandb_verified_runs': len(verified)})
    print(marker.read_text(), flush=True)


if __name__ == '__main__':
    main()
