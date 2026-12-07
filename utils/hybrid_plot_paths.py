"""Consistent figure destinations for hybrid evaluations."""

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path

from utils.paired_test import save


def figure_directory(output):
    output = Path(output).resolve()
    work = output.parent
    manifest = json.loads((work / 'manifest.json').read_text())
    parent = Path(manifest['parent_hybrid_work']) if 'parent_hybrid_work' in manifest else work
    modality = 'text' if manifest['modality'] == 'text' else 'image'
    cutoff = manifest['recall_cutoff'] if 'recall_cutoff' in manifest else (5 if modality == 'text' else 20)
    return parent.parent / 'plots' / modality / f'recall_at_{cutoff}' / output.name


def archive(path):
    if path.exists() or path.is_symlink():
        destination = path.parent / 'old' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        destination.mkdir(parents=True)
        path.rename(destination / path.name)


def link_legacy(legacy, canonical):
    if legacy.is_symlink() and legacy.resolve() == canonical.resolve():
        return
    archive(legacy)
    legacy.symlink_to(os.path.relpath(canonical, legacy.parent))


def save_figure(fig, output, legacy_stem, stem, suffix):
    canonical = figure_directory(output) / f'{stem}.{suffix}'
    canonical.parent.mkdir(parents=True, exist_ok=True)
    archive(canonical)
    fig.savefig(canonical, dpi=180)
    link_legacy(Path(output) / f'{legacy_stem}.{suffix}', canonical)
    return canonical


def normalize_figure(legacy, stem):
    canonical = figure_directory(legacy.parent) / f'{stem}{legacy.suffix}'
    canonical.parent.mkdir(parents=True, exist_ok=True)
    if legacy.is_symlink() and legacy.resolve() == canonical.resolve():
        return canonical
    if legacy.is_symlink():
        raise ValueError(f'Unexpected figure link: {legacy}')
    archive(canonical)
    legacy.rename(canonical)
    link_legacy(legacy, canonical)
    return canonical


def figure_paths(output):
    directory = figure_directory(output)
    return {stem: str(directory / f'{stem}.png') for stem in ('metrics_vs_w', 'winrate_vs_recall')}


def update_index(output):
    directory = figure_directory(output)
    root = directory.parents[2]
    record = dict(modality=directory.parent.parent.name,
                  recall_cutoff=int(directory.parent.name.removeprefix('recall_at_')),
                  method=directory.name, figures=figure_paths(output))
    index = root / 'index.json'
    with (root / 'index.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = json.loads(index.read_text()) if index.exists() else dict(w_range=[0, 1], evaluations=[])
        key = ('modality', 'recall_cutoff', 'method')
        current['evaluations'] = [row for row in current['evaluations']
                                  if any(row[field] != record[field] for field in key)] + [record]
        save(index, current)
