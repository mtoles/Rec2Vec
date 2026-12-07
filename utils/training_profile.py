"""Shared location of a completed retraining run and its resolved analysis inputs."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def training_profile():
    explicit = os.environ['PAPER_ANALYSIS_PROFILE'] if 'PAPER_ANALYSIS_PROFILE' in os.environ else None
    path = Path(explicit) if explicit else ROOT / 'analysis/active_training.json'
    if not path.exists() and not explicit:
        return {}
    return read_profile(path)


def read_profile(path):
    profile = json.loads(Path(path).read_text())
    if 'modality_profiles' in profile:
        sources = []
        for modality, source_path in profile['modality_profiles'].items():
            source = read_profile(ROOT / source_path)
            if 'modality_sources' in source or modality not in source['bases']:
                raise ValueError(f'Invalid modality source: {modality} in {source_path}')
            sources.append(dict(source, modalities=[modality],
                                exclude_styles=profile['exclude_styles']))
        if not sources:
            raise ValueError('No modality profiles configured')
        bases = {m: source['bases'][m] for source in sources for m in source['modalities']}
        if 'reference_profiles' in profile:
            for reference in profile['reference_profiles']:
                source = read_profile(ROOT / reference['path'])
                sources.append(dict(source, modalities=reference['modalities'],
                                    include_negs=reference['negs'], reference=True,
                                    exclude_styles=profile['exclude_styles']))
        if 'additional_profiles' in profile:
            for additional in profile['additional_profiles']:
                source = read_profile(ROOT / additional['path'])
                if any(source['bases'][m] != bases[m] for m in additional['modalities']):
                    raise ValueError('Additional profiles must use the active modality datasets')
                sources.append(dict(source, modalities=additional['modalities'],
                                    include_styles=additional['styles'],
                                    exclude_styles=profile['exclude_styles']))
        return dict(sources[0], bases=bases, modality_sources=sources)
    for name in ('models_root', 'note', 'bases', 'conditions', 'selection'):
        if name not in profile:
            raise ValueError(f'Missing {name} in training profile {path}')
    return profile


def analysis_profiles():
    """Primary paper run plus explicitly requested completed comparison runs."""
    primary = training_profile()
    if not primary:
        return []
    paths = os.environ['PAPER_ANALYSIS_EXTRA_PROFILES'].split(os.pathsep) if 'PAPER_ANALYSIS_EXTRA_PROFILES' in os.environ else []
    if 'modality_sources' in primary:
        if any(paths):
            raise ValueError('Modality profiles cannot be combined with extra comparison profiles')
        return primary['modality_sources']
    profiles = [primary] + [read_profile(path) for path in paths if path]
    for profile in profiles[1:]:
        if profile['bases'] != primary['bases'] or profile['note'] != primary['note']:
            raise ValueError('Additional analysis profiles must share the primary datasets and experiment tag')
    roots = [Path(profile['models_root']).resolve() for profile in profiles]
    if len(set(roots)) != len(roots):
        raise ValueError('Duplicate model roots in analysis profiles')
    return profiles


def condition_source(paper_sh):
    """Explicit custom tables bypass the active profile; the default paper uses it."""
    if Path(paper_sh).resolve() != (ROOT / 'paper.sh').resolve():
        return Path(paper_sh)
    if 'PAPER_CONDITIONS_FILE' in os.environ:
        return Path(os.environ['PAPER_CONDITIONS_FILE'])
    profile = training_profile()
    return Path(profile['conditions']) if profile else Path(paper_sh)
