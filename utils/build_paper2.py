"""Build paper-2 from completed core results without model or dataset operations."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import pandas as pd

from utils.core_results_table import METRICS, NAMES, ordered_table, latex_table

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / 'logs/retrain/multiconir-binary-metric-selection-20261222/multiconir_all_methods.csv'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_if_changed(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() == text:
        return False
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)
    return True


def generate(results, destination):
    work = results.parent
    inputs = [results, work / 'complete.json', work / 'selection_before_test.json', work / 'report_provenance.json']
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(f'Completed core-results input required: {path}')
    completion = json.loads(inputs[1].read_text())
    if completion['test_models'] < 3:
        raise ValueError('Completed three-seed test evaluation required')
    completion = json.loads(inputs[1].read_text())
    if completion['test_models'] < 3:
        raise ValueError('Completed three-seed test evaluation required')
    selection = json.loads(inputs[2].read_text())
    if set(selection['gold']) != set(METRICS):
        raise ValueError('Incomplete InfoNCE validation selection')
    groups = {**selection['standard_losses'], **selection['gold_losses']}
    if set(groups) != set(NAMES):
        raise ValueError('Incomplete loss selection')
    for group in groups.values():
        if set(group) != set(METRICS):
            raise ValueError('Every swept loss must select separately for each metric')
        for cell in group.values():
            configs = [json.loads(Path(path).read_text()) for path in cell['configs']]
            if len(configs) != 3 or {c['seed'] for c in configs} != {42, 43, 44}:
                raise ValueError('Selected setting must contain all three seeds')
    table = ordered_table(pd.read_csv(results, index_col='method'))
    output = latex_table(table)
    changed = write_if_changed(destination, output)
    sources = [Path(__file__), ROOT / 'utils/core_results_table.py']
    provenance = dict(inputs={str(path): sha256(path) for path in inputs},
                      source_sha256={str(path): sha256(path) for path in sources},
                      table_sha256=hashlib.sha256(output.encode()).hexdigest(),
                      computation='Formatting completed evaluation results only; no model or dataset operations')
    write_if_changed(destination.with_suffix('.provenance.json'), json.dumps(provenance, indent=2) + '\n')
    print(('Generated: ' if changed else 'Unchanged: ') + str(destination), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=DEFAULT_RESULTS)
    parser.add_argument('--no-regen', action='store_true', help='Compile the existing generated LaTeX table')
    parser.add_argument('--table-only', action='store_true', help='Generate the table without compiling')
    parser.add_argument('--dry-run', action='store_true', default=os.environ['DRY_RUN'] == '1' if 'DRY_RUN' in os.environ else False)
    args = parser.parse_args()
    paper = ROOT / 'paper-2'
    destination = paper / 'figs/core_results_table.tex'
    command = ['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error', 'main.tex']
    if args.no_regen and args.table_only:
        parser.error('--no-regen and --table-only cannot be combined')
    if args.dry_run:
        if not args.no_regen:
            print(f'Generate {destination} from completed results: {args.results.resolve()}')
        if not args.table_only:
            print(f'Compile in {paper}: ' + ' '.join(command))
        return
    if not args.no_regen:
        generate(args.results.resolve(), destination)
    elif not destination.is_file():
        raise FileNotFoundError(destination)
    if not args.table_only:
        subprocess.run(command, cwd=paper, check=True)
        print('PDF: ' + str(paper / 'main.pdf'), flush=True)


if __name__ == '__main__':
    main()
