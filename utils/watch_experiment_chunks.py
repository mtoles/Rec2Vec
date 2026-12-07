"""Send requested chunk-completion updates to an existing Codex conversation."""

import argparse
import json
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--thread', required=True)
    args = parser.parse_args()
    plan = json.loads((args.work / 'plan.json').read_text())
    receipt = args.work / 'chunk_notifications.json'
    sent = json.loads(receipt.read_text()) if receipt.exists() else []
    stages = plan['stages']
    while True:
        for index, stage in enumerate(stages, 1):
            name = stage['name']
            marker = args.work / name / 'complete.json'
            if not marker.is_file() or name in sent:
                continue
            completed = json.loads(marker.read_text())
            if completed['models'] != stage['models']:
                raise ValueError('Chunk marker differs from the frozen plan')
            message = (f"Requested experiment update: chunk {index}/{len(stages)} ({name}) completed, "
                       f"{stage['models']} models. Verify {marker} and {args.work / 'status.json'}, "
                       'then report a brief status and remaining ETA to the user. Do not restart or change experiments.')
            subprocess.run(['codex', 'queue', '--thread', args.thread, '--message', message, '--resume'], check=True)
            sent.append(name)
            receipt.write_text(json.dumps(sent, indent=2) + '\n')
            print(json.dumps({'notified': name, 'chunk': index}), flush=True)
        state = json.loads((args.work / 'status.json').read_text())
        if state['phase'] == 'failed':
            subprocess.run(['codex', 'queue', '--thread', args.thread, '--message',
                            f"Requested experiment alert: {args.work} failed. Inspect status.json and report the failure to the user. Do not restart without diagnosing it.",
                            '--resume'], check=True)
            break
        if len(sent) == len(stages):
            break
        time.sleep(30)


if __name__ == '__main__':
    main()
