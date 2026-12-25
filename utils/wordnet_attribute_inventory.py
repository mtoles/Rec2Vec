"""Export sense-specific adjective groups and the requested dataset specification."""

import argparse
import json
from pathlib import Path

import nltk
from nltk.corpus import wordnet


def build(corpus, output, minimum):
    nltk.data.path.insert(0, str(corpus))
    groups = []
    for synset in sorted(wordnet.all_synsets(pos=wordnet.ADJ), key=lambda item: item.name()):
        if len(set(synset.lemma_names())) < minimum:
            continue
        groups.append({'characteristic': synset.name().rsplit('.', 2)[0].replace('_', ' '),
                       'synset': synset.name(), 'meaning': synset.definition(),
                       'synonyms': [word.replace('_', ' ') for word in synset.lemma_names()]})
    report = {
        'wordnet_version': wordnet.get_version(), 'minimum_raw_synonyms': minimum,
        'group_count': len(groups),
        'distinct_lemma_count': len({word for group in groups for word in group['synonyms']}),
        'total_group_entries': sum(len(group['synonyms']) for group in groups),
        'status': 'Candidate inventory and requested specification; dataset not generated.',
        'requested_protocol': {
            'document_count': 10000, 'document_split': [.6, .2, .2],
            'attribute_split': [.6, .2, .2], 'synonym_split': [.6, .2, .2],
            'max_positive_attributes': 5, 'max_negated_attributes': 5,
            'unmentioned_attributes': 'Absent for retrieval distance; distinct unmentioned state for ternary probes.',
            'probe_metrics': ['balanced_accuracy', 'macro_f1', 'accuracy'],
            'review_required_before_training': True,
        },
        'groups': groups,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = [f'# WordNet {wordnet.get_version()} adjective groups with at least {minimum} entries', '',
             'Raw inventory; spelling variants and polysemous terms are retained here. Dataset generation has not started.', '',
             '| Characteristic | Intended sense | Count | Full synonym group |',
             '|---|---|---:|---|']
    for group in groups:
        lines.append('| ' + group['characteristic'] + ' | ' + group['meaning'].replace('|', '/')
                     + ' | ' + str(len(group['synonyms'])) + ' | ' + ', '.join(group['synonyms']) + ' |')
    output.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    saved = json.loads(output.with_suffix('.json').read_text())
    if saved != report:
        raise ValueError('Saved inventory differs from generated inventory')
    print(json.dumps({key: report[key] for key in ('group_count', 'distinct_lemma_count', 'total_group_entries')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--minimum', type=int, default=6)
    args = parser.parse_args()
    if args.minimum < 2:
        raise ValueError('A synonym group must have at least two entries')
    build(args.corpus, args.output, args.minimum)


if __name__ == '__main__':
    main()
