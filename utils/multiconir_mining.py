"""Select seven negatives from each training family's supplied pool."""

import json
from pathlib import Path

from utils.multiconir import batch_plan


def gold_selection(families):
    if any(family['split'] != 'train' for family in families):
        raise ValueError('GOLD selection must use training families only')
    result = {}
    for family in families:
        distances = family['hard_distances']
        if len(distances) != 10 or len(set(distances)) != 10 or sorted(distances) != list(range(1, 11)):
            raise ValueError('Expected ten distinct measured violation counts')
        result[family['family_id']] = sorted(range(10), key=lambda i: (distances[i], i))[:7]
    return result


def selected_batch_plan(families, config):
    from utils.train_multiconir import digest
    path = Path(config['hard_selection'])
    if digest(path) != config['hard_selection_sha256']:
        raise ValueError('Frozen negative selection changed')
    selection = json.loads(path.read_text())
    if set(selection) != {family['family_id'] for family in families}:
        raise ValueError('Negative selection changes the training population')
    if any(len(indices) != 7 or len(set(indices)) != 7
           or any(type(i) is not int or not 0 <= i < 10 for i in indices)
           for indices in selection.values()):
        raise ValueError('Expected seven distinct indices from each own ten-negative pool')
    plans = batch_plan(families, seed=config['batch_seed'])
    for plan in plans:
        plan['hard_negative_indices'] = [selection[identity] for identity in plan['family_ids']]
    return plans
