"""Per-category adjective inventory.

For each hard-coded category noun, collect every product whose title mentions
that noun, POS-tag the titles, and report the most frequent adjectives. These
adjectives are the candidate "attribute x" values (red, cotton, waterproof, ...)
we want to probe the embedding space with.

Output: JSON of {noun: {n_products, top_adjectives: [[adj, count, pct], ...]}}
"""

import argparse
import json
import os
from collections import Counter, defaultdict

NOUNS = [
    "case",
    "bag",
    "shirt",
    "shoe",
    "dress",
    "pant",
    "box",
    "toy",
    "holder",
    "boot",
]

# adjectives that carry no product attribute information
ADJ_STOPWORDS = {
    "other", "same", "such", "more", "most", "many", "much", "own", "new",
    "great", "perfect", "best", "good", "different", "available", "free",
    "ideal", "easy", "extra", "high", "low", "full",
}


def is_adjective(tok) -> bool:
    lemma = tok.lemma_.lower()
    return (
        tok.pos_ == "ADJ"
        and tok.is_alpha
        and len(lemma) > 2
        and lemma not in ADJ_STOPWORDS
    )


def main():
    # spaCy and the tagger are only needed to build the inventory; importing them at module
    # level would make NOUNS unreadable to a caller that just wants the category list.
    import spacy

    from analysis.kw_pos_tagger import NOUN_POS, load_titles

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    parser.add_argument("--n_examples", type=int, default=None)
    parser.add_argument("--n_titles", type=int, default=None, help="subsample titles")
    parser.add_argument("--top_n", type=int, default=20)
    parser.add_argument("--n_process", type=int, default=32)
    parser.add_argument("--out", default="tmp/noun_adjectives.json")
    args = parser.parse_args()

    titles = load_titles(args.split, args.n_examples)
    if args.n_titles:
        titles = titles[: args.n_titles]

    nlp = spacy.load("en_core_web_sm", exclude=["parser", "senter", "ner"])

    targets = set(NOUNS)
    adj_counts = defaultdict(Counter)
    n_products = Counter()

    docs = nlp.pipe(
        (t.lower() for t in titles), batch_size=200, n_process=args.n_process
    )
    for doc in docs:
        nouns = {t.lemma_.lower() for t in doc if t.pos_ in NOUN_POS}
        hits = targets & nouns
        if not hits:
            continue
        adjs = Counter(t.lemma_.lower() for t in doc if is_adjective(t))
        for noun in hits:
            n_products[noun] += 1
            adj_counts[noun].update(adjs.keys())  # document frequency

    out = {}
    for noun in NOUNS:
        n = n_products[noun]
        out[noun] = {
            "n_products": n,
            "top_adjectives": [
                [adj, c, round(100 * c / n, 2)]
                for adj, c in adj_counts[noun].most_common(args.top_n)
            ],
        }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out}")

    for noun in NOUNS:
        top = out[noun]["top_adjectives"][:10]
        print(f"\n{noun} (n={out[noun]['n_products']})")
        print("  " + ", ".join(f"{a} {p}%" for a, _, p in top))


if __name__ == "__main__":
    main()
