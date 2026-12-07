"""VLM-score only the rows repair_image_hard_negatives marked as placeholders.

Scores the placeholder rows (2,040 of 12,957) in parallel threads; the API-side retries and
backoff live in utils.retry.retry_vlm_with_fallback. Each row gets its own seeded rng, so
the output is deterministic regardless of thread completion order. The already-scored rows
pass through untouched.

    python -m utils.score_repaired_pairs \
        --raw dataset/deepfashion-inshop-image-triplets_hf_20000_repaired.jsonl \
        --out dataset/deepfashion-inshop-image-triplets_hf_20000_repaired_scored.jsonl
"""

import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from preprocess_images import (
    DEFAULT_MODEL_ID,
    generate_visual_distance_example,
    get_visual_common_and_differentiating_features,
)
from utils.retry import print_cost_report


def score_row(row, model_id, max_distance, seed, index):
    features = get_visual_common_and_differentiating_features(
        row["positive_product"], row["hard_neg_product"], model_id=model_id)
    if features is None:
        return None
    common, unique_pos, unique_neg, neither = features
    if not (unique_pos or unique_neg):
        # No unique features on either side: no query can separate the pair.
        return None
    generated = generate_visual_distance_example(
        item=row["item"],
        common_features=common,
        unique_pos_features=unique_pos,
        unique_neg_features=unique_neg,
        neither_features=neither,
        max_distance=max_distance,
        rng=random.Random(seed + index),
    )
    row.update(generated)
    row["hard_negative_distance_source"] = model_id
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--max-distance", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=int(os.getenv("MAX_WORKERS", "32")))
    args = parser.parse_args()

    rows = [json.loads(l) for l in open(args.raw, encoding="utf-8") if l.strip()]
    todo = [r for r in rows if r.get("hard_negative_distance_source") == "placeholder_for_vlm"]
    done = [r for r in rows if r.get("hard_negative_distance_source") != "placeholder_for_vlm"]
    print(f"{len(done):,} rows already scored, {len(todo):,} to score "
          f"with {args.model_id} on {args.workers} workers")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(score_row, r, args.model_id, args.max_distance, args.seed, i)
                   for i, r in enumerate(todo)]
        scored = [f.result() for f in tqdm(futures, desc="Scoring repaired pairs")]
    failed = sum(1 for s in scored if s is None)
    scored = [s for s in scored if s is not None]

    with open(args.out, "w", encoding="utf-8") as out:
        for r in done + scored:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(done) + len(scored):,} rows -> {args.out} ({failed} failed and were dropped)")
    print_cost_report()


if __name__ == "__main__":
    main()
