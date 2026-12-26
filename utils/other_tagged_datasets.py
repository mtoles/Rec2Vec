"""CUAD, WDC-PAVE and UDA-CSPaper adapters for the shared retrieval benchmark."""

import argparse
import csv
import json
from pathlib import Path
import re

from transformers import AutoTokenizer

from analysis.dataset_attribute_prevalence import MISSING
from utils.prepare_tagged_dataset import prepare
from utils.synthetic_attribute_protocol import ROOT, digest, read


def csv_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def normalized_name(value):
    return ''.join(character for character in value.casefold() if character.isalnum())


def cuad_documents(raw, full):
    rows = csv_rows(raw / 'cuad_master.csv')
    binary = [name for name in rows[0] if name.endswith('Answer')
              and {row[name] for row in rows} == {'Yes', 'No'}]
    if len(binary) != 33:
        raise ValueError('Expected the 33 explicit binary CUAD attributes')
    texts = read(full)['data']
    lookup = {normalized_name(row['title']): row for row in texts}
    if len(lookup) != len(texts):
        raise ValueError('Ambiguous normalized CUAD document names')
    result = []
    for row in rows:
        key = normalized_name(Path(row['Filename']).stem)
        contract = lookup[key]
        text = '\n\n'.join(paragraph['context'] for paragraph in contract['paragraphs'])
        title = row['Document Name-Answer'] or contract['title']
        attributes = [name.rsplit('-', 1)[0].strip() for name in binary if row[name] == 'Yes']
        result.append(dict(id=row['Filename'], title=title, text=text, attributes=attributes,
                           split_group=row['Filename']))
    return result, [name.rsplit('-', 1)[0].strip() for name in binary]


def predicates(field, values, mode):
    present = sorted({' '.join(value.split()).casefold() for value in values if value.strip().casefold() not in MISSING})
    if mode == 'presence':
        return [field.casefold() + ' is annotated'] if present else []
    if mode == 'values':
        return [field.casefold() + ' = ' + value for value in present]
    raise ValueError('Declare field/value or field-presence predicates')


def pave_documents(raw, mode):
    records = [json.loads(line) for split in ('train_large', 'test') for line in
               (raw / f'wdc_with_all_attributes_normalized_{split}.jsonl').read_text().splitlines()]
    if len({row['id'] for row in records}) != len(records):
        raise ValueError('Duplicate WDC-PAVE source IDs')
    result = []
    for row in records:
        text = '\n'.join(part for part in (row['input_title'], row['input_description']) if part.strip())
        attributes = sorted({predicate for field, values in row['target_scores'].items()
                             for predicate in predicates(field, values, mode)})
        if row['cluster_id'] is None:
            raise ValueError('WDC-PAVE requires source product-cluster identifiers')
        result.append(dict(id=str(row['id']), title=row['input_title'], text=text, attributes=attributes,
                           split_group='product-cluster-' + str(row['cluster_id']), category=row['category']))
    return result


def cspaper_documents(raw, text_directory, mode):
    rows = csv_rows(raw / 'uda_CSPaper_CSPaper.csv')
    result, missing = [], []
    for row in rows:
        path = text_directory / (row['pdf_filename'] + '.txt')
        if not path.is_file():
            missing.append(row['pdf_filename'])
            continue
        attributes = sorted({predicate for field, value in row.items()
                             if field not in ('pdf_filename', 'paper_name')
                             for predicate in predicates(field, value.split('||'), mode)})
        arxiv = re.match(r'^(\d{4}\.\d{4,5})v\d+_', row['pdf_filename'])
        result.append(dict(id=row['pdf_filename'], title=row['paper_name'], text=path.read_text(),
                           attributes=attributes, split_group=arxiv[1] if arxiv else row['pdf_filename']))
    return result, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('cuad', 'wdc-pave', 'uda-cspaper'), required=True)
    parser.add_argument('--raw', type=Path, default=ROOT / 'tmp/dataset_attribute_prevalence/raw')
    parser.add_argument('--cuad-full', type=Path, default=ROOT / 'tmp/other-dataset-sources/cuad_full.json')
    parser.add_argument('--uda-text', type=Path, default=ROOT / 'tmp/other-dataset-sources/cspaper-text')
    parser.add_argument('--predicate-mode', choices=('values', 'presence'))
    parser.add_argument('--closed-world', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    schema = None
    if args.dataset == 'cuad':
        documents, schema = cuad_documents(args.raw, args.cuad_full)
        sources = [args.raw / 'cuad_master.csv', args.cuad_full]
        provenance = {'sources': {str(path): digest(path) for path in sources},
                      'labels': '33 explicit Yes/No clause-presence annotations; other columns excluded.',
                      'text_join': 'Exact alphanumeric/case-normalized document filename join.'}
    else:
        if args.predicate_mode is None or not args.closed_world:
            parser.error('Declare --predicate-mode and --closed-world for field/value datasets')
        if args.dataset == 'wdc-pave':
            documents = pave_documents(args.raw, args.predicate_mode)
            sources = [args.raw / f'wdc_with_all_attributes_normalized_{split}.jsonl' for split in ('train_large', 'test')]
            provenance = {'sources': {str(path): digest(path) for path in sources},
                          'labels': args.predicate_mode, 'grouping': 'Product clusters remain in one split.'}
        else:
            documents, missing = cspaper_documents(args.raw, args.uda_text, args.predicate_mode)
            provenance = {'annotation_sha256': digest(args.raw / 'uda_CSPaper_CSPaper.csv'),
                          'labels': args.predicate_mode, 'missing_source_documents': missing,
                          'text_sources': {str(path): digest(path) for path in args.uda_text.glob('*.txt')}}
            manifest = args.uda_text.parent / 'cspaper_source_manifest.json'
            provenance['source_manifest_sha256'] = digest(manifest)
            if not documents:
                raise ValueError('No full paper texts available; do not use annotation rows as model input')
    provenance['adapter_sha256'] = digest(__file__)
    reference = read(ROOT / 'logs/retrain/multiconir-standard-losses-20261222/configs/mse-mined_e10_v20_seed42.json')
    tokenizer = AutoTokenizer.from_pretrained(reference['model_name'], revision=reference['model_revision'], local_files_only=True)
    item_type = {'cuad': 'contract', 'wdc-pave': 'product', 'uda-cspaper': 'research paper'}[args.dataset]
    prepare(documents, args.output, tokenizer, args.dataset, item_type, provenance,
            closed_world=args.closed_world, split_local_values=args.predicate_mode == 'values',
            attribute_vocabulary=schema,
            conflict_policy='exclude' if args.dataset == 'cuad' else 'union')


if __name__ == '__main__':
    main()
