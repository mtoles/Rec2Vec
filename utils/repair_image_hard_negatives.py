"""Replace colorway-variant hard negatives with actually different garments.

derive_product_id kept DeepFashion's colorway suffix, so two colorways of one garment
counted as different products and 2,040/12,957 hard negatives were the anchor garment in
another color -- visually the same design, and carrying the identical color/description
metadata. choose_negative now excludes same-garment candidates at build time; this script
repairs the *existing* raw jsonl without touching the 10,917 valid pairs, because a full
rebuild would reshuffle every pair and invalidate all 13k VLM feature extractions instead
of just these.

Repaired rows get hard_negative_distance_source="placeholder_for_vlm" and empty feature
lists; run the companion scorer to re-extract features for exactly those rows:

    python -m utils.repair_image_hard_negatives \
        --raw dataset/deepfashion-inshop-image-triplets_hf_20000.jsonl \
        --out dataset/deepfashion-inshop-image-triplets_hf_20000_repaired.jsonl
"""

import argparse
import collections
import json
import random

from preprocess_images import derive_garment_id, record_category

CLEARED_LIST_FIELDS = [
    "selected_pos_features", "selected_neg_features",
    "selected_common_features", "selected_neither_features",
    "full_common_features", "full_unique_pos_features",
    "full_unique_neg_features", "full_neither_features",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--category-key", default="category2")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [json.loads(l) for l in open(args.raw, encoding="utf-8") if l.strip()]

    # Candidate pool: every distinct product seen in any role, one representative image each.
    pool = {}
    for r in rows:
        for role in ("positive_product", "hard_neg_product", "easy_neg_product"):
            p = r[role]
            pool.setdefault(p["product_id"], p)
    by_category = collections.defaultdict(list)
    for p in pool.values():
        by_category[record_category(p, args.category_key)].append(p)
    for v in by_category.values():
        v.sort(key=lambda p: p["product_id"])  # deterministic order before sampling

    rng = random.Random(args.seed)
    repaired = unfixable = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for r in rows:
            pos = r["positive_product"]
            anchor_garment = derive_garment_id(pos["product_id"])
            if derive_garment_id(r["hard_neg_product"]["product_id"]) != anchor_garment:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                continue

            category = record_category(pos, args.category_key)
            candidates = [p for p in by_category[category]
                          if derive_garment_id(p["product_id"]) != anchor_garment]
            if not candidates:
                unfixable += 1  # nothing else in this category; drop the row
                continue
            new_neg = rng.choice(candidates)

            r["hard_neg_product"] = new_neg
            r["hard_negative_product_id"] = new_neg["product_id"]
            r["hard_negative_category"] = record_category(new_neg, args.category_key)
            # The old features described the old pair; force re-extraction for this row.
            r["hard_negative_distance_source"] = "placeholder_for_vlm"
            r["query_distance"] = None
            r["nl_query"] = ""
            r["rephrased_query"] = ""
            for field in CLEARED_LIST_FIELDS:
                r[field] = []
            repaired += 1
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    kept = len(rows) - repaired - unfixable
    print(f"{len(rows):,} rows: {kept:,} untouched, {repaired:,} re-paired "
          f"(need VLM re-extraction), {unfixable:,} dropped (no other garment in category)")


if __name__ == "__main__":
    main()
