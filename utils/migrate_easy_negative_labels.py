"""One-off migration: strip the easy-negative sentinel out of query_distance.

Datasets built before utils/distance_labels.py encoded "this is a random negative" as a
number in query_distance -- -1.0 from preprocess_text.py, max_distance*2 (= 20.0) from
preprocess_images.py. Training keyed on -1, so images silently kept 20 as a real distance.

This rewrites those rows to null, leaving negative_example_source as the only marker. Hard
negatives are untouched, and the script refuses to run if any hard negative carries a
sentinel value (which would mean the source column cannot be trusted).

    python -m utils.migrate_easy_negative_labels dataset/processed/<name> [...] [--dry-run]
"""

import argparse
import os
import shutil
import tempfile

from datasets import load_from_disk

from utils.distance_labels import EASY_NEGATIVE_SOURCE, LEGACY_EASY_SENTINELS, SOURCE_COLUMN


def migrate(path, dry_run=False):
    dataset = load_from_disk(path)
    if SOURCE_COLUMN not in dataset.column_names:
        raise ValueError(f"{path}: no '{SOURCE_COLUMN}' column; cannot identify easy negatives")
    if "query_distance" not in dataset.column_names:
        raise ValueError(f"{path}: no 'query_distance' column")

    sources = dataset[SOURCE_COLUMN]
    distances = dataset["query_distance"]
    easy = [s == EASY_NEGATIVE_SOURCE for s in sources]

    n_easy = sum(easy)
    already_null = sum(1 for d, e in zip(distances, easy) if e and d is None)
    hard_with_sentinel = [
        d for d, e in zip(distances, easy)
        if not e and d is not None and any(abs(d - s) < 1e-9 for s in LEGACY_EASY_SENTINELS)
    ]
    if hard_with_sentinel:
        raise ValueError(
            f"{path}: {len(hard_with_sentinel)} hard negatives carry a sentinel value "
            f"{sorted(set(hard_with_sentinel))}. Refusing to migrate -- "
            f"'{SOURCE_COLUMN}' and query_distance disagree about which rows are easy.")

    easy_values = sorted({d for d, e in zip(distances, easy) if e and d is not None})
    print(f"{path}\n  rows={len(dataset):,} easy={n_easy:,} "
          f"(already null: {already_null:,}, sentinel values seen: {easy_values})")
    if n_easy == already_null:
        print("  already migrated, nothing to do")
        return False
    if dry_run:
        print("  --dry-run, not writing")
        return False

    migrated = dataset.map(
        lambda row: {"query_distance": None if row[SOURCE_COLUMN] == EASY_NEGATIVE_SOURCE
                     else row["query_distance"]},
        desc="Nulling easy-negative distances",
    )

    # save_to_disk cannot overwrite the directory it loaded from, so stage beside it and swap.
    parent = os.path.dirname(os.path.abspath(path.rstrip("/"))) or "."
    staging = tempfile.mkdtemp(prefix=".migrate_", dir=parent)
    staged = os.path.join(staging, "data")
    migrated.save_to_disk(staged)
    del migrated, dataset

    backup = path.rstrip("/") + ".pre_migration"
    os.rename(path.rstrip("/"), backup)
    os.rename(staged, path.rstrip("/"))
    shutil.rmtree(staging, ignore_errors=True)
    print(f"  migrated; previous copy kept at {backup}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Processed dataset directories")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for path in args.paths:
        migrate(path, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
