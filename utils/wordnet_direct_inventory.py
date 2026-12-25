"""Select direct adjective oppositions sharing an explicit WordNet attribute noun."""

from collections import defaultdict

from utils.wordnet_attribute_splits import attribute_partitions, expression_families, spelling_family


NEGATIVE_PREFIXES = ('un', 'non', 'in', 'im', 'ir', 'il', 'dis', 'a')


def negative_form(first, second):
    first, second = spelling_family(first), spelling_family(second)
    return any(first == prefix + second for prefix in NEGATIVE_PREFIXES)


def inventory(wordnet, seed):
    pairs = {}
    for synset in wordnet.all_synsets(pos=wordnet.ADJ):
        for lemma in synset.lemmas():
            for opposite in lemma.antonyms():
                target = opposite.synset()
                if target.pos() not in ('a', 's'):
                    continue
                key = tuple(sorted((synset.name(), target.name())))
                shared = sorted({noun.name() for noun in synset.attributes()}
                                & {noun.name() for noun in target.attributes()})
                if not shared:
                    continue
                if key not in pairs:
                    pairs[key] = {'attribute_nouns': shared, 'links': {}}
                first, second = (lemma, opposite) if synset.name() == key[0] else (opposite, lemma)
                if first.syntactic_marker() in ('a', 'ip') or second.syntactic_marker() in ('a', 'ip'):
                    continue
                names = (first.name(), second.name())
                pairs[key]['links'][names] = (first, second)
    by_dimension = defaultdict(list)
    raw_records = []
    for key, pair in sorted(pairs.items()):
        if not pair['links']:
            continue
        links = sorted(pair['links'].values(), key=lambda item: (
            -min(item[0].count(), item[1].count()), -(item[0].count() + item[1].count()),
            len(item[0].name()) + len(item[1].name()), item[0].name(), item[1].name()))
        first, second = links[0]
        if negative_form(first.name(), second.name()) or (
                not negative_form(second.name(), first.name()) and second.count() > first.count()):
            first, second = second, first
        record = {'pair': list(key), 'positive_word': first.name().replace('_', ' '),
                  'negative_word': second.name().replace('_', ' '),
                  'positive_synset': first.synset().name(), 'negative_synset': second.synset().name(),
                  'positive_meaning': first.synset().definition(), 'negative_meaning': second.synset().definition(),
                  'positive_usage_count': first.count(), 'negative_usage_count': second.count(),
                  'positive_synonyms': [lemma.name().replace('_', ' ') for lemma in first.synset().lemmas()],
                  'negative_synonyms': [lemma.name().replace('_', ' ') for lemma in second.synset().lemmas()],
                  'shared_attribute_nouns': pair['attribute_nouns'],
                  'morphological_opposition': negative_form(first.name(), second.name()) or negative_form(second.name(), first.name())}
        raw_records.append(record)
        for noun in pair['attribute_nouns']:
            by_dimension[noun].append(record)
    selected = []
    for noun, choices in sorted(by_dimension.items()):
        best = sorted(choices, key=lambda row: (-min(row['positive_usage_count'], row['negative_usage_count']),
                                              -(row['positive_usage_count'] + row['negative_usage_count']), row['pair']))[0]
        noun_synset = wordnet.synset(noun)
        noun_lemma = sorted(noun_synset.lemmas(), key=lambda lemma: (-lemma.count(), lemma.name()))[0]
        selected.append(dict(best, attribute_synset=noun, dimension=noun_lemma.name().replace('_', ' '),
                             dimension_meaning=noun_synset.definition()))
    retained, used_pairs, excluded = [], set(), []
    for group in sorted(selected, key=lambda row: (-wordnet.synset(row['attribute_synset']).lemmas()[0].count(), row['attribute_synset'])):
        key = tuple(group['pair'])
        if key in used_pairs:
            excluded.append({'attribute_synset': group['attribute_synset'], 'reason': 'Same selected adjective opposition already represents another linked attribute noun.'})
            continue
        used_pairs.add(key)
        retained.append(group)
    retained.sort(key=lambda row: row['attribute_synset'])
    used_surface_pairs = set()
    for group in sorted(retained, key=lambda row: (
            row['dimension'] != wordnet.synset(row['attribute_synset']).lemmas()[0].name().replace('_', ' '),
            -wordnet.synset(row['attribute_synset']).lemmas()[0].count(), row['attribute_synset'])):
        noun_words = [group['dimension'], *[lemma.name().replace('_', ' ')
                                          for lemma in wordnet.synset(group['attribute_synset']).lemmas()]]
        for name in dict.fromkeys(noun_words):
            key = (tuple(sorted((group['positive_word'].casefold(), group['negative_word'].casefold()))), name.casefold())
            if key not in used_surface_pairs:
                used_surface_pairs.add(key)
                if name != group['dimension']:
                    group['original_dimension_label'] = group['dimension']
                    group['dimension'] = name
                break
        else:
            raise ValueError(f'No unambiguous noun label for {group["attribute_synset"]}')
    adapters = [{'synonyms': [row['positive_word'], row['negative_word'], row['dimension']]} for row in retained]
    units = expression_families(adapters)
    partitions = attribute_partitions(adapters, seed, units)
    for index, group in enumerate(retained):
        group['attribute_index'] = index
        group['attribute_partition'] = partitions[index]
        group['query_expression'] = f'{group["positive_word"]} ({group["dimension"]})'
        group['negative_expression'] = f'{group["negative_word"]} ({group["dimension"]})'
    return retained, {'raw_direct_shared_attribute_pairs': len(pairs), 'raw_attribute_nouns': len(by_dimension),
                      'raw_candidate_pairs': raw_records, 'excluded_duplicate_dimension_pairs': excluded}
