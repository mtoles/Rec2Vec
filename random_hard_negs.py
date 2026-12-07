"""Replace every train-split hard negative with a uniform random product.

The control for hard-negative mining of any kind: the same rows, split and queries as the
input, but each train-split hard negative is a product drawn uniformly from the train pool
(the products the train rows mention), excluding the query's own positives. The row keeps
negative_example_source = random, so a graded loss labels it at the easy distance and an
ungraded loss sees one more random product. Validation and test rows are untouched.

Pool, split and row filter are the ones mine_hard_negs.py uses, so this dataset differs from
the mined sibling only in how the negative was chosen.

Output: <dataset>_random-<kind>/ with random_report.json and random_rows.jsonl.

    python random_hard_negs.py dataset/processed/<dataset> --modality text --query-kinds rephrased
"""

import argparse
import json
import os
import random
from collections import defaultdict

from datasets import load_from_disk

from mine_hard_negs import ID_COLUMNS, apply, columns, row_splits
from train import QUERY_COLUMNS
from utils.distance_labels import EASY_NEGATIVE_SOURCE


def draw(dataset, modality, kind, seed):
    anchor_column = QUERY_COLUMNS[kind]
    pos_id_col, neg_id_col = ID_COLUMNS[modality]
    splits = row_splits(dataset, anchor_column, seed)
    cols = columns(dataset, [anchor_column, "negative_example_source", "positive_example",
                             "negative_example", pos_id_col, neg_id_col,
                             "positive_category", "negative_category"])
    sources, anchors = cols["negative_example_source"], cols[anchor_column]
    positives, negatives = cols["positive_example"], cols["negative_example"]
    pos_ids, neg_ids = cols[pos_id_col], cols[neg_id_col]
    has_category = "positive_category" in cols

    train_rows = [i for i, s in enumerate(splits) if s == "train"]
    pool = list(dict.fromkeys([positives[i] for i in train_rows] + [negatives[i] for i in train_rows]))
    pool_index = {item: j for j, item in enumerate(pool)}
    item_id, item_category = {}, {}
    for i in train_rows:
        item_id[positives[i]] = pos_ids[i]
        item_id[negatives[i]] = neg_ids[i]
        if has_category:
            item_category[positives[i]] = cols["positive_category"][i]
            item_category[negatives[i]] = cols["negative_category"][i]
    positives_of = defaultdict(set)
    for i in train_rows:
        positives_of[anchors[i]].add(pool_index[positives[i]])

    hard_rows = [i for i in train_rows if sources[i] != EASY_NEGATIVE_SOURCE]
    print(f"[{kind}] train rows {len(train_rows):,} | hard rows to replace {len(hard_rows):,} "
          f"| pool {len(pool):,} | unique queries {len(positives_of):,}")

    rng = random.Random(seed)
    records = {}
    for i in hard_rows:
        excluded = positives_of[anchors[i]]
        j = rng.randrange(len(pool))
        while j in excluded:
            j = rng.randrange(len(pool))
        records[i] = {
            "row": i,
            "query": anchors[i],
            "positive_id": pos_ids[i],
            "labeled_negative_id": neg_ids[i],
            "labeled_source": sources[i],
            "mined_id": item_id[pool[j]],
            "mined_item": pool[j],
        }
    return records, item_id, item_category


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="processed HuggingFace dataset directory")
    ap.add_argument("--modality", choices=["text", "multimodal"], required=True)
    ap.add_argument("--query-kinds", nargs="+", choices=list(QUERY_COLUMNS), required=True)
    ap.add_argument("--split-seed", type=int, default=42, help="train.py --split-seed; also seeds the draw")
    ap.add_argument("--out-root", default=None, help="write outputs here instead of beside the input")
    args = ap.parse_args()

    dataset = load_from_disk(args.dataset)
    print(f"{args.dataset}: {len(dataset):,} rows")
    base = os.path.basename(args.dataset.rstrip("/"))
    root = args.out_root or os.path.dirname(args.dataset.rstrip("/"))
    for kind in args.query_kinds:
        records, item_id, item_category = draw(dataset, args.modality, kind, args.split_seed)
        out_dir = os.path.join(root, f"{base}_random-{kind}")
        out = apply(dataset, records, args.modality, item_id, item_category, source=EASY_NEGATIVE_SOURCE)
        out.save_to_disk(out_dir)
        summary = {"query_kind": kind, "seed": args.split_seed, "n_replaced": len(records),
                   "n_pool": len(item_id), "input": args.dataset, "output": out_dir,
                   "n_output_rows": len(out),
                   "n_random_equals_labeled": sum(r["mined_id"] == r["labeled_negative_id"] for r in records.values())}
        print(json.dumps(summary, indent=2))
        with open(os.path.join(out_dir, "random_report.json"), "w") as f:
            json.dump(summary, f, indent=2)
        with open(os.path.join(out_dir, "random_rows.jsonl"), "w") as f:
            for rec in records.values():
                f.write(json.dumps(rec) + "\n")
        print(f"[{kind}] saved {len(out):,} rows to {out_dir}")


if __name__ == "__main__":
    main()
