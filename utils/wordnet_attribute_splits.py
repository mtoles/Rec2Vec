"""Partition attribute senses and lexical families without sharing held-out forms."""

from collections import Counter
import hashlib
import re

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array


PARTITIONS = ('train', 'validation', 'test')
SPELLINGS = (
    ('colour', 'color'), ('flavour', 'flavor'), ('odour', 'odor'), ('sulph', 'sulf'),
    ('grey', 'gray'), ('marvellous', 'marvelous'), ('gruelling', 'grueling'),
    ('aesthetic', 'esthetic'),
)


def spelling_family(word):
    result = re.sub('[^a-z0-9]', '', word.casefold())
    for original, replacement in SPELLINGS:
        result = result.replace(original, replacement)
    return result


def allocate_counts(total):
    raw = np.array((.6, .2, .2)) * total
    counts = np.floor(raw).astype(int)
    for index in np.argsort(-(raw - counts), kind='stable')[:total - int(counts.sum())]:
        counts[index] += 1
    if total >= 3 and (counts == 0).any():
        for index in np.flatnonzero(counts == 0):
            donor = int(np.argmax(counts))
            counts[donor] -= 1
            counts[index] += 1
    return counts.tolist()


def expression_families(groups):
    families = {spelling_family(word) for group in groups for word in group['synonyms']}
    links = {family: {family} for family in families}
    for group in groups:
        for word in group['synonyms']:
            tokens = re.findall('[a-z0-9]+', word.casefold())
            full = spelling_family(word)
            for start in range(len(tokens)):
                for end in range(start + 1, len(tokens) + 1):
                    part = spelling_family(' '.join(tokens[start:end]))
                    if part in families:
                        links[full].add(part)
                        links[part].add(full)
    remaining, units = set(families), {}
    while remaining:
        component, pending = set(), [min(remaining)]
        while pending:
            current = pending.pop()
            if current in component:
                continue
            component.add(current)
            pending.extend(links[current] - component)
        remaining -= component
        for family in component:
            units[family] = min(component)
    return units


def eligible_groups(groups):
    units = expression_families(groups)
    excluded = []
    selected = []
    for group in groups:
        count = len({units[spelling_family(word)] for word in group['synonyms']})
        if count < 4:
            excluded.append({'synset': group['synset'], 'expression_family_count': count,
                             'reason': 'Fewer than four families for distinct query, train, validation and test pools.'})
        else:
            selected.append(group)
    return selected, excluded


def choose_components(components, target):
    choices = {0: ()}
    for index, component in enumerate(components):
        for size, previous in list(choices.items()):
            updated = size + len(component)
            if updated <= target and updated not in choices:
                choices[updated] = (*previous, index)
        if target in choices:
            return set(choices[target])
    raise ValueError('Cannot achieve the requested attribute split with lexical components intact')


def attribute_partitions(groups, seed, units):
    by_family = {}
    for index, group in enumerate(groups):
        for family in {units[spelling_family(word)] for word in group['synonyms']}:
            if family not in by_family:
                by_family[family] = set()
            by_family[family].add(index)
    unseen = set(range(len(groups)))
    components = []
    while unseen:
        component, pending = set(), [min(unseen)]
        while pending:
            index = pending.pop()
            if index in component:
                continue
            component.add(index)
            for word in groups[index]['synonyms']:
                pending.extend(by_family[units[spelling_family(word)]] - component)
        unseen -= component
        components.append(component)
    rng = np.random.default_rng(seed)
    components = [components[index] for index in rng.permutation(len(components))]
    targets = allocate_counts(len(groups))
    assignment = {}
    for partition, target in zip(('validation', 'test'), targets[1:]):
        selected = choose_components(components, target)
        for index in selected:
            for attribute in components[index]:
                assignment[attribute] = partition
        components = [component for index, component in enumerate(components) if index not in selected]
    for component in components:
        for attribute in component:
            assignment[attribute] = 'train'
    return assignment


def lexical_partitions(groups, seed, units):
    families = [{units[spelling_family(word)] for word in group['synonyms']} for group in groups]
    frequency = Counter(family for group in families for family in group)
    queries = []
    for group in groups:
        exclusive = [word for word in group['synonyms'] if frequency[units[spelling_family(word)]] == 1]
        if not exclusive:
            raise ValueError(f'No exclusive query expression for {group["synset"]}')
        queries.append(group['characteristic'] if group['characteristic'] in exclusive else exclusive[0])
    query_families = {units[spelling_family(word)] for word in queries}
    documents = [group - query_families for group in families]
    if any(len(group) < 3 for group in documents):
        raise ValueError('At least three non-query spelling families are required')
    all_families = sorted(set().union(*documents))
    indices = {family: index for index, family in enumerate(all_families)}
    binary_count = 3 * len(all_families)
    variable_count = binary_count + 6 * len(groups)
    costs = np.zeros(variable_count)
    costs[:binary_count] = np.random.default_rng(seed).uniform(0, 1e-6, binary_count)
    costs[binary_count:] = 1.
    lower = np.zeros(variable_count)
    upper = np.r_[np.ones(binary_count), np.full(variable_count - binary_count, np.inf)]
    integrality = np.r_[np.ones(binary_count), np.zeros(variable_count - binary_count)]
    row_indices, columns, values, constraint_low, constraint_high = [], [], [], [], []

    def constraint(cols, coefficients, low, high):
        row = len(constraint_low)
        row_indices.extend([row] * len(cols))
        columns.extend(cols)
        values.extend(coefficients)
        constraint_low.append(low)
        constraint_high.append(high)

    for family in all_families:
        constraint([3 * indices[family] + role for role in range(3)], [1.] * 3, 1, 1)
    for index, families_for_group in enumerate(documents):
        targets = allocate_counts(len(families_for_group))
        for role in range(3):
            cols = [3 * indices[family] + role for family in sorted(families_for_group)]
            constraint(cols, [1.] * len(cols), 1, np.inf)
            positive = binary_count + 6 * index + 2 * role
            constraint([*cols, positive, positive + 1], [*([1.] * len(cols)), -1., 1.],
                       targets[role], targets[role])
    matrix = coo_array((values, (row_indices, columns)), shape=(len(constraint_low), variable_count)).tocsc()
    matrix.indices = matrix.indices.astype(np.int32)
    matrix.indptr = matrix.indptr.astype(np.int32)
    result = milp(costs, integrality=integrality, bounds=Bounds(lower, upper),
                  constraints=LinearConstraint(matrix, constraint_low, constraint_high),
                  options={'time_limit': 60., 'mip_rel_gap': 0.})
    if not result.success:
        raise ValueError(f'Cannot split lexical families: {result.message}')
    assignment = {family: PARTITIONS[int(np.argmax(result.x[3 * index:3 * index + 3]))]
                  for family, index in indices.items()}
    output = []
    for group, query in zip(groups, queries):
        pools = {partition: [word for word in group['synonyms']
                            if units[spelling_family(word)] not in query_families
                            and assignment[units[spelling_family(word)]] == partition]
                 for partition in PARTITIONS}
        if any(not pool for pool in pools.values()):
            raise ValueError('Empty lexical partition')
        output.append(dict(group, query_expression=query, document_expressions=pools,
                           expression_families={word: units[spelling_family(word)] for word in group['synonyms']}))
    return output


def split_inventory(inventory, seed):
    groups = inventory['groups']
    units = expression_families(groups)
    attributes = attribute_partitions(groups, seed, units)
    result = lexical_partitions(groups, seed + 1, units)
    for index, group in enumerate(result):
        group['attribute_index'] = index
        group['attribute_partition'] = attributes[index]
    return result


def signature_split(positive_attributes, seed):
    encoded = ','.join(map(str, sorted(positive_attributes)))
    value = int(hashlib.sha256(f'{seed}:{encoded}'.encode()).hexdigest()[:16], 16) / 2 ** 64
    return 'train' if value < .6 else 'validation' if value < .8 else 'test'
