"""Cache unique ESCI products with their title noun/adjective lemmas.

One spaCy pass over all unique US products; writes a parquet with the product
text we embed at eval time plus the lemma sets we use to define attribute
labels (e.g. "is 'black' in this shoe's title?").

Output columns: product_id, product_title, product_text, nouns, adjs
"""

import argparse
import os

import pandas as pd
import spacy
from datasets import load_dataset

from analysis.kw_pos_tagger import NOUN_POS
from analysis.noun_adjectives import is_adjective

OUT = "tmp/products_labeled.parquet"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    parser.add_argument("--n_examples", type=int, default=None)
    parser.add_argument("--n_process", type=int, default=32)
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()

    ds = load_dataset("tasksource/esci")[args.split]
    if args.n_examples:
        ds = ds.select(range(args.n_examples))
    df = pd.DataFrame(ds)
    df = df[df["product_locale"] == "us"]
    df = df.drop_duplicates("product_id")
    df = df[["product_id", "product_title", "product_text"]].dropna()
    print(f"{len(df)} unique us products")

    nlp = spacy.load("en_core_web_sm", exclude=["parser", "senter", "ner"])
    titles = df["product_title"].tolist()

    nouns, adjs = [], []
    docs = nlp.pipe(
        (t.lower() for t in titles), batch_size=200, n_process=args.n_process
    )
    for doc in docs:
        nouns.append(sorted({t.lemma_.lower() for t in doc if t.pos_ in NOUN_POS}))
        adjs.append(sorted({t.lemma_.lower() for t in doc if is_adjective(t)}))

    df["nouns"] = nouns
    df["adjs"] = adjs
    # keep a strict-noun column too (units/filler removed), same rule as the
    # head-noun analysis
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"wrote {args.out} ({len(df)} rows)")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
