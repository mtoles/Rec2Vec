"""Replace selected document adjectives with curated synonyms; retain canonical queries."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from utils.synthetic_attributes import ATTRIBUTES, SPLITS, distance_matrix, validate


SYNONYMS = {
    'large': ('big',),
    'shiny': ('lustrous',),
    'heavy': ('weighty',),
    'transparent': ('see-through',),
    'edible': ('eatable',),
    'expensive': ('costly', 'pricey'),
}


def rewrite(row, rng):
    result = dict(row)
    clauses = row['document'].removeprefix('Thing: ').removesuffix('.').split('; ')
    expressions = {}
    revised = []
    for clause in clauses:
        attribute = clause.split()[-1]
        if attribute not in ATTRIBUTES:
            raise ValueError(f'Unexpected source clause: {clause}')
        expression = rng.choice(SYNONYMS[attribute]) if attribute in SYNONYMS else attribute
        expressions[attribute] = expression
        revised.append(clause[:-len(attribute)] + expression)
    result['document'] = 'Thing: ' + '; '.join(revised) + '.'
    result['document_expressions'] = expressions
    return result


def violated_conditions(query, candidate):
    return [attribute if requested == 1 else f'not {attribute}'
            for attribute, requested, state in zip(ATTRIBUTES, query['states'], candidate['states'])
            if (requested == 1 and state != 1) or (requested == -1 and state == 1)]


def preview_examples(rows, seed):
    rng = random.Random(seed)
    selected = [row for row in rows if row['split'] == 'train']
    states = np.array([row['states'] for row in selected])
    indices = rng.sample(range(len(selected)), 3)
    distances = distance_matrix(states[indices], states)
    result = []
    for query_index, values in zip(indices, distances):
        query = selected[query_index]
        shuffled = list(range(len(selected)))
        rng.shuffle(shuffled)
        ordered = sorted((index for index in shuffled if values[index] > 0), key=lambda index: int(values[index]))
        negatives = []
        for index in ordered[:2]:
            candidate = selected[index]
            violations = violated_conditions(query, candidate)
            if len(violations) != int(values[index]):
                raise ValueError('Violation explanation disagrees with distance')
            negatives.append({'id': candidate['id'], 'document': candidate['document'],
                              'distance': int(values[index]), 'violated_conditions': violations,
                              'states': candidate['states']})
        result.append({'id': query['id'], 'split': query['split'], 'query': query['query'],
                       'positive': {'id': query['id'], 'document': query['document'], 'distance': 0,
                                    'states': query['states']}, 'hard_negatives': negatives})
    return result


def preview_markdown(examples):
    lines = ['# Synonym dataset: three seeded random training queries', '']
    for number, example in enumerate(examples, 1):
        lines.extend([f'## Example {number}: {example["id"]}', '', f'**Query:** {example["query"]}', '',
                      f'**Positive, distance 0:** {example["positive"]["document"]}', ''])
        for index, negative in enumerate(example['hard_negatives'], 1):
            lines.extend([f'**Hard negative {index}, distance {negative["distance"]}:** {negative["document"]}', '',
                          '**Fails:** ' + ', '.join(negative['violated_conditions']) + '.', ''])
    return '\n'.join(lines)


def build(source, output, seed):
    if output.exists():
        raise FileExistsError(output)
    source_report = json.loads((source / 'report.json').read_text())
    rng = random.Random(seed)
    originals, rows = [], []
    for split in SPLITS:
        path = source / f'{split}.jsonl'
        if hashlib.sha256(path.read_bytes()).hexdigest() != source_report['sha256'][path.name]:
            raise ValueError('Source split changed')
        split_rows = [json.loads(line) for line in path.read_text().splitlines()]
        originals.extend(split_rows)
        rows.extend(rewrite(row, rng) for row in split_rows)
    validate(rows)
    replacements = Counter()
    for original, row in zip(originals, rows):
        for field in ('id', 'query', 'states', 'split', 'binary_signature'):
            if original[field] != row[field]:
                raise ValueError(f'Semantic source field changed: {field}')
        for index, attribute in enumerate(ATTRIBUTES):
            state = row['states'][index]
            words = row['document'].replace(';', '').replace('.', '').split()
            if state == 0:
                if attribute in row['document_expressions']:
                    raise ValueError('Unmentioned attribute received an expression')
                continue
            expression = row['document_expressions'][attribute]
            position = words.index(expression)
            if words[position - 1] != ('not' if state == -1 else 'is'):
                raise ValueError('Document polarity changed')
            if attribute in SYNONYMS:
                if attribute in words or expression not in SYNONYMS[attribute]:
                    raise ValueError('Translated attribute vocabulary is not disjoint')
                replacements[f'{attribute} -> {expression}'] += 1
    examples = preview_examples(rows, seed + 1)
    output.mkdir(parents=True)
    for split in SPLITS:
        with (output / f'{split}.jsonl').open('w') as handle:
            for row in rows:
                if row['split'] == split:
                    handle.write(json.dumps(row) + '\n')
    report = dict(source_report, protocol='synthetic-synonym-attributes-v1', seed=seed,
                  source_seed=source_report['seed'], synonym_seed=seed,
                  source=str(source.resolve()), source_sha256=source_report['sha256'],
                  synonym_lexicon=SYNONYMS, synonym_attributes=list(SYNONYMS),
                  literal_attributes=[attribute for attribute in ATTRIBUTES if attribute not in SYNONYMS],
                  replacements=dict(replacements), preview_ids=[example['id'] for example in examples],
                  lexical_split='Same curated synonym inventory across train, validation and test; unseen-synonym generalization is not tested.',
                  query_style='Original canonical query text; only document attribute expressions change.',
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    report['checks'] = dict(source_report['checks'], source_semantics_and_splits_unchanged=True,
                            disjoint_attribute_words_for_translated_attributes=True,
                            document_polarities_preserved=True)
    report['sha256'] = {f'{split}.jsonl': hashlib.sha256((output / f'{split}.jsonl').read_bytes()).hexdigest()
                        for split in SPLITS}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    (output / 'preview.json').write_text(json.dumps(examples, indent=2) + '\n')
    (output / 'preview.md').write_text(preview_markdown(examples) + '\n')
    print(preview_markdown(examples))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=47)
    args = parser.parse_args()
    build(args.source, args.output, args.seed)


if __name__ == '__main__':
    main()
