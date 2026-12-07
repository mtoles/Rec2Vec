"""Keyword clustering analysis over ESCI product titles.

Goal: find the largest natural "category" of products so we can have an LLM
label attribute presence/absence within that category and compare how well
our embedding space separates on that attribute vs. the baseline.

result: in the top 150 all we get are "case", "bag", and a ton of adjectives
"""

import argparse
import re
from collections import Counter

import pandas as pd
from datasets import load_dataset

TOKEN_RE = re.compile(r"[a-z][a-z'-]+")

STOPWORDS = {
    "the", "and", "for", "with", "you", "your", "not", "are", "from", "that",
    "this", "his", "her", "its", "our", "their", "all", "any", "can", "has",
    "have", "was", "will", "one", "two", "out", "off", "per", "pcs", "pack",
    "set", "inch", "size", "new", "use", "used",
}


def load_titles(split: str = "train", n_examples: int = None) -> pd.Series:
    ds = load_dataset("tasksource/esci")[split]
    if n_examples:
        ds = ds.select(range(n_examples))
    df = pd.DataFrame(ds)
    df = df[df["product_locale"] == "us"]
    titles = df.drop_duplicates("product_id")["product_title"].dropna()
    print(f"{len(df)} us rows -> {len(titles)} unique products")
    return titles


def top_words(titles: pd.Series) -> Counter:
    counts = Counter()
    for title in titles:
        counts.update(
            set(w for w in TOKEN_RE.findall(title.lower()) if w not in STOPWORDS)
        )
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    parser.add_argument("--n_examples", type=int, default=None)
    parser.add_argument("--top_n", type=int, default=150)
    args = parser.parse_args()

    titles = load_titles(args.split, args.n_examples)
    counts = top_words(titles)

    n = len(titles)
    print(f"\ntop {args.top_n} title keywords (document frequency over unique products)")
    for word, c in counts.most_common(args.top_n):
        print(f"{word:<20} {c:>8}  {100 * c / n:5.2f}%")


if __name__ == "__main__":
    main()
