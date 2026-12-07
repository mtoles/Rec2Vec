"""POS-based category extraction over ESCI product titles.

Bare word frequency is dominated by attributes (black, white, large). Here we
POS-tag titles and keep nouns, then reduce each title to a single *head noun*
(the category word) so we can find the largest product categories.

Head-noun heuristic for product titles: take the leading noun phrase, i.e. all
tokens before the first preposition / conjunction / punctuation, and use the
last NOUN in that prefix ("Anker Fast Charging Wall Charger for iPhone" -> charger).
Fall back to the last NOUN in the whole title.
"""

import argparse
import os
from collections import Counter

import pandas as pd
import spacy
from datasets import load_dataset

CACHE = "tmp/us_titles.txt"
BREAK_POS = {"ADP", "CCONJ", "SCONJ", "PUNCT"}
NOUN_POS = {"NOUN", "PROPN"}

# units / packaging / generic filler that are grammatically nouns but not categories
UNIT_WORDS = {
    "inch", "inche", "mm", "cm", "oz", "ounce", "lb", "lbs", "pound", "ft",
    "foot", "feet", "gram", "g", "kg", "ml", "l", "liter", "gallon", "quart",
    "pack", "count", "piece", "pc", "pcs", "set", "ct", "size", "x", "%", "|",
    "pair", "unit", "item", "product", "color", "colour", "style",
    "gift", "day", "year", "month", "pop", "us", "quantity", "value", "series",
}


def load_titles(split: str, n_examples: int) -> list:
    if n_examples is None and os.path.exists(CACHE):
        with open(CACHE) as f:
            titles = [line.rstrip("\n") for line in f]
        print(f"loaded {len(titles)} cached titles from {CACHE}")
        return titles

    ds = load_dataset("tasksource/esci")[split]
    if n_examples:
        ds = ds.select(range(n_examples))
    df = pd.DataFrame(ds)
    df = df[df["product_locale"] == "us"]
    titles = df.drop_duplicates("product_id")["product_title"].dropna().tolist()
    print(f"{len(df)} us rows -> {len(titles)} unique products")

    if n_examples is None:
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        with open(CACHE, "w") as f:
            f.write("\n".join(t.replace("\n", " ") for t in titles))
    return titles


def is_noun(tok) -> bool:
    lemma = tok.lemma_.lower()
    return (
        tok.pos_ in NOUN_POS
        and tok.is_alpha
        and len(lemma) > 1
        and lemma not in UNIT_WORDS
    )


def head_noun(doc):
    """Last noun of the leading noun phrase, else last noun in the title."""
    head = None
    for tok in doc:
        if tok.pos_ in BREAK_POS:
            break
        if is_noun(tok):
            head = tok.lemma_.lower()
    if head is not None:
        return head
    nouns = [t.lemma_.lower() for t in doc if is_noun(t)]
    return nouns[-1] if nouns else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    parser.add_argument("--n_examples", type=int, default=None)
    parser.add_argument("--n_titles", type=int, default=None, help="subsample titles")
    parser.add_argument("--top_n", type=int, default=50)
    parser.add_argument("--n_process", type=int, default=16)
    args = parser.parse_args()

    titles = load_titles(args.split, args.n_examples)
    if args.n_titles:
        titles = titles[: args.n_titles]

    nlp = spacy.load("en_core_web_sm", exclude=["parser", "senter", "ner"])

    heads = Counter()
    nouns = Counter()
    # titles are title-cased, which makes the tagger call most category words
    # PROPN; lowercasing first gives far more accurate NOUN tags
    docs = nlp.pipe((t.lower() for t in titles), batch_size=200, n_process=args.n_process)
    for doc in docs:
        h = head_noun(doc)
        if h:
            heads[h] += 1
        nouns.update({t.lemma_.lower() for t in doc if is_noun(t)})

    n = len(titles)
    print(f"\ntop {args.top_n} HEAD NOUNS (category of the product), n={n}")
    for w, c in heads.most_common(args.top_n):
        print(f"{w:<20} {c:>8}  {100 * c / n:5.2f}%")

    print(f"\ntop {args.top_n} ALL NOUNS (document frequency), n={n}")
    for w, c in nouns.most_common(args.top_n):
        print(f"{w:<20} {c:>8}  {100 * c / n:5.2f}%")


if __name__ == "__main__":
    main()
