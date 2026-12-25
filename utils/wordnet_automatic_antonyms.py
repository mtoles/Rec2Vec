"""Automatic antonym realizations with lexical holdouts and a reproducible audit sample."""

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import random

import nltk
from nltk.corpus import wordnet

from utils.build_wordnet_attribute_data import digest, markdown_preview
from utils.expand_wordnet_queries import previews
from utils.synthetic_attribute_protocol import load_rows, read, write
from utils.wordnet_attribute_splits import PARTITIONS, expression_families, spelling_family


def candidates(group):
    source = wordnet.synset(group['synset'])
    bases = [(source, 'direct')]
    if not any(lemma.antonyms() for lemma in source.lemmas()):
        bases = [(head, 'broader_adjective') for head in source.similar_tos() if head.pos() == 'a']
    result = []
    seen = set()
    for base, route in bases:
        for lemma in base.lemmas():
            for antonym in lemma.antonyms():
                key = (antonym.name(), antonym.synset().name(), base.name())
                if key in seen:
                    continue
                seen.add(key)
                result.append({'expression': antonym.name().replace('_', ' '), 'route': route,
                               'source_synset': source.name(), 'source_meaning': source.definition(),
                               'base_synset': base.name(), 'base_meaning': base.definition(),
                               'link_from': lemma.name().replace('_', ' '),
                               'opposite_synset': antonym.synset().name(),
                               'opposite_meaning': antonym.synset().definition()})
    return sorted(result, key=lambda row: (row['expression'], row['opposite_synset'], row['base_synset']))


def hash_choice(values, key, seed):
    number = int(hashlib.sha256(f'{seed}:{key}'.encode()).hexdigest()[:16], 16)
    return values[number % len(values)]


def allocate(groups, paths, seed):
    extended = [dict(group, synonyms=list(dict.fromkeys([*group['synonyms'], *[row['expression'] for row in paths[index]]])))
                for index, group in enumerate(groups)]
    units = expression_families(extended)
    existing_attributes, existing_roles, source_folds = {}, {}, {}
    query_units = {units[spelling_family(group['query_expression'])] for group in groups}
    for index, group in enumerate(groups):
        for word in group['synonyms']:
            unit = units[spelling_family(word)]
            if unit not in existing_attributes:
                existing_attributes[unit] = set()
            existing_attributes[unit].add(group['attribute_partition'])
        for role in PARTITIONS:
            for word in group['document_expressions'][role]:
                unit = units[spelling_family(word)]
                if unit not in existing_roles:
                    existing_roles[unit] = set()
                existing_roles[unit].add(role)
        for path in paths[index]:
            unit = units[spelling_family(path['expression'])]
            if unit not in source_folds:
                source_folds[unit] = []
            source_folds[unit].append(group['attribute_partition'])
    ownership = {}
    for unit in sorted(source_folds):
        attributes = sorted(existing_attributes[unit]) if unit in existing_attributes else []
        roles = sorted(existing_roles[unit]) if unit in existing_roles else []
        if unit in query_units or len(attributes) > 1 or len(roles) > 1:
            ownership[unit] = {'allowed': False, 'reason': 'Existing query vocabulary or conflicting held-out vocabularies'}
            continue
        attribute_partition = attributes[0] if attributes else hash_choice(sorted(source_folds[unit]), unit, seed)
        role = roles[0] if roles else hash_choice(['train'] * 3 + ['validation', 'test'], unit, seed + 1)
        ownership[unit] = {'allowed': True, 'attribute_partition': attribute_partition, 'synonym_partition': role}
    return units, ownership


def rewrite(row, groups, paths, units, ownership, rng):
    result = copy.deepcopy(row)
    used = {units[spelling_family(fact['document_expression'])] for fact in row['document_facts']}
    replacements = []
    for fact in result['document_facts']:
        if fact['state'] != -1:
            continue
        index = fact['attribute_index']
        options = []
        for path in paths[index]:
            unit = units[spelling_family(path['expression'])]
            owner = ownership[unit]
            if (owner['allowed'] and owner['attribute_partition'] == groups[index]['attribute_partition']
                    and (row['condition'] == 'unseen_attributes' or owner['synonym_partition'] == row['split'])
                    and unit not in used):
                options.append(path)
        if not options:
            continue
        chosen = rng.choice(options)
        original_clause = 'is not ' + fact['document_expression']
        new_clause = 'is ' + chosen['expression']
        clauses = result['document'].removeprefix('Thing: ').removesuffix('.').split('; ')
        if clauses.count(original_clause) != 1:
            raise ValueError('Source document clause cannot be identified uniquely')
        clauses[clauses.index(original_clause)] = new_clause
        result['document'] = 'Thing: ' + '; '.join(clauses) + '.'
        used.add(units[spelling_family(chosen['expression'])])
        replacement = dict(chosen, attribute_index=index, canonical_expression=groups[index]['query_expression'],
                           original_clause=original_clause, replacement_clause=new_clause)
        replacements.append(replacement)
        fact['original_document_expression'] = fact['document_expression']
        fact['document_expression'] = chosen['expression']
        fact['realization'] = 'positive_antonym_for_negative_attribute'
        fact['antonym_rule'] = chosen
    result['antonym_replacements'] = replacements
    return result


def flags_for(row, groups):
    positives = row['document_positive_attributes']
    query_negatives = set(row['query_negated_attributes'])
    flags = []
    for replacement in row['antonym_replacements']:
        opposite = replacement['opposite_synset']
        for group in groups:
            if group['synset'] == opposite:
                index = group['attribute_index']
                if index not in positives:
                    flags.append({'type': 'new_positive_sense_missing_from_labels', 'attribute_index': index})
                if index in query_negatives:
                    flags.append({'type': 'query_negative_contradicted_by_new_positive_sense', 'attribute_index': index})
        for index in positives:
            source = wordnet.synset(groups[index]['synset'])
            heads = {source.name(), *[head.name() for head in source.similar_tos() if head.pos() == 'a']}
            if replacement['base_synset'] in heads:
                flags.append({'type': 'opposes_another_positive_via_same_broader_adjective', 'attribute_index': index})
    return flags


def build(source, output, corpus, seed, sample_size):
    if output.exists():
        raise FileExistsError(output)
    nltk.data.path.insert(0, str(corpus))
    groups = read(source / 'attributes.json')
    paths = [candidates(group) for group in groups]
    units, ownership = allocate(groups, paths, seed)
    originals = [row for split in PARTITIONS for row in load_rows(source, split)]
    rng = random.Random(seed)
    rows = [rewrite(row, groups, paths, units, ownership, rng) for row in originals]
    changes = []
    for original, row in zip(originals, rows):
        for name in ('id', 'split', 'condition', 'query', 'query_states', 'document_states',
                     'query_positive_attributes', 'query_negated_attributes'):
            if original[name] != row[name]:
                raise ValueError(f'Semantic source field changed: {name}')
        row['automatic_semantic_flags'] = flags_for(row, groups)
        for replacement in row['antonym_replacements']:
            changes.append(dict(replacement, document_id=row['id'], split=row['split'], condition=row['condition'],
                                query=row['query'], original_document=original['document'],
                                modified_document=row['document'], automatic_flags=row['automatic_semantic_flags']))
    if len(changes) < sample_size:
        raise ValueError('Too few antonym occurrences for the specified audit sample')
    sample = random.Random(seed + 1).sample(changes, sample_size)
    for index, item in enumerate(sample):
        item['audit_id'] = index
    output.mkdir(parents=True)
    for split in PARTITIONS:
        with (output / f'{split}.jsonl').open('w') as handle:
            for row in rows:
                if row['split'] == split:
                    handle.write(json.dumps(row) + '\n')
    for name in ('attributes.json', 'WORDNET_LICENSE.txt'):
        (output / name).write_bytes((source / name).read_bytes())
    write(output / 'antonym_candidates.json', {group['synset']: candidates_for_group for group, candidates_for_group in zip(groups, paths)})
    write(output / 'antonym_vocabulary.json', ownership)
    write(output / 'audit_sample.json', sample)
    examples = previews(rows, seed + 2)
    write(output / 'preview.json', examples)
    (output / 'preview.md').write_text(markdown_preview(examples))
    report = {
        'protocol': 'wordnet-automatic-antonym-negatives-v1', 'seed': seed, 'source': str(source.resolve()),
        'source_report_sha256': digest(source / 'report.json'), 'wordnet_version': wordnet.get_version(),
        'rule': 'Use direct lemma antonyms when present; otherwise use lemma antonyms of immediate adjective heads reached by similar_to. Use only the explicitly linked opposite lemma. Rewrite eligible explicit negative document facts as positive antonym expressions.',
        'status': 'Candidate data: automatic rule, pending semantic-noise audit; no models trained on this version.',
        'raw_groups_with_direct_antonyms': sum(any(path['route'] == 'direct' for path in group) for group in paths),
        'raw_groups_with_broader_antonyms': sum(any(path['route'] == 'broader_adjective' for path in group) for group in paths),
        'raw_groups_without_candidates': sum(not group for group in paths),
        'changed_clauses': len(changes), 'changed_documents': sum(bool(row['antonym_replacements']) for row in rows),
        'groups_used': len({row['source_synset'] for row in changes}),
        'changes_by_route': dict(Counter(row['route'] for row in changes)),
        'changes_by_split': dict(Counter(row['split'] for row in changes)),
        'automatic_flag_counts': dict(Counter(flag['type'] for row in rows for flag in row['automatic_semantic_flags'])),
        'automatic_flagged_documents': sum(bool(row['automatic_semantic_flags']) for row in rows),
        'audit': {'sample_unit': 'Uniform sample without replacement of actual antonym replacement occurrences',
                  'sample_size': sample_size, 'seed': seed + 1, 'reviews': 'Not yet labeled'},
        'semantic_note': 'A WordNet similar_to edge is not a proved logical implication. Automatic flags are diagnostics, not a measured semantic error rate.',
        'lexical_guards': 'Query expression families excluded; existing attribute and synonym folds preserved; new opposite families assigned one attribute fold and one synonym fold.',
        'code_sha256': digest(__file__),
        'sha256': {f'{split}.jsonl': digest(output / f'{split}.jsonl') for split in PARTITIONS},
    }
    write(output / 'report.json', report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=61)
    parser.add_argument('--sample-size', type=int, default=100)
    args = parser.parse_args()
    build(args.source, args.output, args.corpus, args.seed, args.sample_size)


if __name__ == '__main__':
    main()
