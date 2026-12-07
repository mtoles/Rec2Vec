"""Unified trainer for the text and multimodal retrieval models.

One script for both modalities, selected with --modality {text,multimodal}. Everything a
condition needs is shared -- dataset preparation, label construction, loss selection,
trainer setup, final evaluation -- and the two genuinely modality-specific concerns are
isolated below: how documents are encoded (strings vs image paths loaded as PIL images)
and which base model is the default. Splitting is data-driven rather than per modality:
image datasets require a precomputed document-disjoint `split` column;
legacy text datasets without one use a seeded query-level split.

Supersedes train_text.py and train_multimodal.py.
"""

from collections import defaultdict
from enum import Enum
import argparse
import json
import os
from typing import Any, Dict, Iterable, List

from datasets import Dataset, Value, load_from_disk
from PIL import Image
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses,
    util,
)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.base.sampler import NoDuplicatesBatchSampler
from sentence_transformers.training_args import BatchSamplers
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import numpy as np
import torch
import wandb
import yaml

from utils.distance_transform import DistanceTransform, transform_normalized_distance
from utils.graded_losses import (
    BatchGradedMarginMSELoss, GradedExponentialInfoNCELoss, GradedSigLIPLoss,
    # Retired: GradedInfoNCELoss, MarginInfoNCELoss. Use exponential InfoNCE v3.
)
from utils.distance_labels import (
    DEFAULT_MAX_DISTANCE, MINED_NEGATIVE_SOURCE, default_easy_negative_distance, to_training_labels,
)
from utils.run_naming import build_output_dir, build_run_name, parse_normalizer
from utils.training_plan import RETIRED_INFONCE_STYLES
from utils.infonce_variants import ExperimentalInfoNCELoss, VARIANT_STYLES, PACKED_STYLES, pack_distance_labels
from utils.count_infonce import COUNT_STYLE, CountInfoNCELoss, pack_count_labels
from utils.distance_ablation import FLAG_BASES, GRADED_COSENT, V18_STYLE, FixedHardDistanceLoss
from utils.clean_infonce_variants import CleanInfoNCELoss
from utils.alpha_infonce import ALPHA_STYLE, AlphaInfoNCELoss
from utils.signed_v12 import SIGNED_STYLE, SignedV12Loss, pack_raw_distance_labels
from utils.signed_v12_bf16 import (
    SCALED_STYLE, SCALED_BASELINE_STYLE, GRADED_STYLES as BF16_GRADED_STYLES,
    BASELINE_STYLES as BF16_BASELINE_STYLES, BF16V12Loss,
)
from utils.inbatch_control import INBATCH_STYLE, InBatchInfoNCELoss

# Which dataset column each query kind trains on.
QUERY_COLUMNS = {
    "original": "original_query",
    "synthetic": "nl_query",
    "rephrased": "rephrased_query",
}

DEFAULT_MODELS = {
    "text": "sentence-transformers/all-mpnet-base-v2",
    "multimodal": "sentence-transformers/clip-ViT-B-32",
}


class TrainingStyle(Enum):
    BASELINE_TRIPLET = "baseline-triplet"
    INFONCE = "infonce"
    INFONCE_ALPHA = "infonce-alpha"
    INFONCE_V12_SIGNED = "infonce-v12-signed"
    INFONCE_V12_UNIT_BF16 = "infonce-v12-unit-bf16"
    INFONCE_2B_UNIT_BF16 = "infonce-2b-unit-bf16"
    INFONCE_V12_S20_BF16 = "infonce-v12-s20-bf16"
    INFONCE_2B_S20_BF16 = "infonce-2b-s20-bf16"
    INFONCE_INBATCH_FP32 = "infonce-inbatch-fp32"
    INFONCE_MINED = "infonce-mined"
    SIGLIP_MINED = "siglip-mined"
    COSENT = "cosent"
    OURS_COSENT = "ours-cosent"
    COSENT_GRADED = "cosent-graded"
    INFONCE_OURS_V18 = "infonce-ours-v18"
    INFONCE_V18_FLAG = "infonce-v18-flag"
    MSE_FLAG = "mse-flag"
    SIGLIP_FLAG = "siglip-flag"
    OURS_MSE = "ours-mse"
    OURS_MSE_BATCHED = "ours-mse-batched"
    MSE_MINED = "mse-mined"
    # OURS_INFONCE = "ours-infonce"  # Retired; use INFONCE_OURS_V3.
    OURS_SIGLIP = "ours-siglip"
    # OURS_INFONCE_MARGIN = "ours-infonce-margin"  # Retired; use INFONCE_OURS_V3.
    INFONCE_OURS_V3 = "infonce-ours-v3"
    INFONCE_OURS_V4 = "infonce-ours-v4"
    INFONCE_OURS_V5 = "infonce-ours-v5"
    INFONCE_OURS_V6 = "infonce-ours-v6"
    INFONCE_OURS_V7 = "infonce-ours-v7"
    INFONCE_OURS_V8 = "infonce-ours-v8"
    INFONCE_OURS_V9 = "infonce-ours-v9"
    INFONCE_OURS_V10 = "infonce-ours-v10"
    INFONCE_DCL = "infonce-dcl"
    INFONCE_FP32 = "infonce-fp32"
    INFONCE_V3_FP32 = "infonce-v3-fp32"
    INFONCE_OURS_V19 = "infonce-ours-v19"
    SIGLIP_V3 = "siglip-v3"
    OURS_MSE_REVERSED = "ours-mse-reversed"
    CLASSIC_MSE = "classic-mse"
    MSE = "mse"


TRIPLET_STYLES = (
    *BF16_BASELINE_STYLES,
    INBATCH_STYLE,
    TrainingStyle.BASELINE_TRIPLET.value,
    TrainingStyle.INFONCE_DCL.value,
    TrainingStyle.INFONCE_FP32.value,
    TrainingStyle.INFONCE.value,
    TrainingStyle.INFONCE_MINED.value,
    TrainingStyle.SIGLIP_MINED.value,
    TrainingStyle.COSENT.value,
    TrainingStyle.OURS_COSENT.value,
    GRADED_COSENT,
    TrainingStyle.MSE.value,
)
LABELED_STYLES = (
    *BF16_GRADED_STYLES,
    SIGNED_STYLE,
    ALPHA_STYLE,
    *FLAG_BASES, V18_STYLE,
    *PACKED_STYLES,
    TrainingStyle.OURS_MSE.value,
    TrainingStyle.OURS_MSE_BATCHED.value,
    TrainingStyle.MSE_MINED.value,
    # TrainingStyle.OURS_INFONCE.value,  # Retired.
    TrainingStyle.OURS_SIGLIP.value,
    # TrainingStyle.OURS_INFONCE_MARGIN.value,  # Retired.
    TrainingStyle.INFONCE_OURS_V3.value,
    TrainingStyle.SIGLIP_V3.value,
    TrainingStyle.OURS_MSE_REVERSED.value,
    TrainingStyle.CLASSIC_MSE.value,
)
PAIR_STYLES = (TrainingStyle.CLASSIC_MSE.value, TrainingStyle.COSENT.value,
               TrainingStyle.OURS_COSENT.value, TrainingStyle.MSE.value, GRADED_COSENT)


# ---------------------------------------------------------------------------
# Image handling -- the multimodal side's document encoding
# ---------------------------------------------------------------------------

def load_rgb_image(path: str) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def add_image_transform(dataset: Dataset, image_columns: Iterable[str]) -> Dataset:
    image_columns = tuple(image_columns)

    def transform(batch: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
        batch = dict(batch)
        for column in image_columns:
            if column in batch:
                batch[column] = [load_rgb_image(path) for path in batch[column]]
        return batch

    return dataset.with_transform(transform)


class ImageCorpusInformationRetrievalEvaluator(InformationRetrievalEvaluator):
    """InformationRetrievalEvaluator that treats document/corpus values as image paths."""

    def embed_inputs(
        self,
        model: SentenceTransformer,
        sentences,
        encode_fn_name: str | None = None,
        prompt_name: str | None = None,
        prompt: str | None = None,
        **kwargs,
    ):
        if encode_fn_name == "document":
            sentences = [load_rgb_image(path) if isinstance(path, str) else path for path in sentences]
        return super().embed_inputs(
            model,
            sentences,
            encode_fn_name=encode_fn_name,
            prompt_name=prompt_name,
            prompt=prompt,
            **kwargs,
        )


def encode_documents(
    model: SentenceTransformer,
    documents: List[str],
    modality: str,
    batch_size: int,
    show_progress_bar: bool,
):
    """Embed documents: strings directly for text, image paths loaded as PIL for multimodal."""
    if modality == "text":
        return model.encode(
            documents,
            batch_size=batch_size,
            convert_to_tensor=True,
            show_progress_bar=show_progress_bar,
        )

    embeddings = []
    iterator = range(0, len(documents), batch_size)
    if show_progress_bar:
        iterator = tqdm(iterator, desc="Encoding images")
    for start in iterator:
        images = [load_rgb_image(path) for path in documents[start : start + batch_size]]
        embeddings.append(
            model.encode(images, batch_size=batch_size, convert_to_tensor=True, show_progress_bar=False)
        )
        for image in images:
            image.close()
    return torch.cat(embeddings, dim=0) if embeddings else torch.empty(0)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def prep_ds_for_ir_eval(dataset: Dataset, query_key: str, pos_key: str, neg_key: str, show_progress: bool = True):
    corpus_items = sorted(set(list(dataset[pos_key]) + list(dataset[neg_key])))
    corpus = {str(i): item for i, item in enumerate(corpus_items)}
    reverse_corpus = {item: cid for cid, item in corpus.items()}

    queries = {}
    relevant_docs = defaultdict(set)
    query_to_id = {}

    iterator = tqdm(range(len(dataset)), desc="Preparing IR evaluation") if show_progress else range(len(dataset))
    for i in iterator:
        ex = dataset[i]
        query = ex[query_key]
        if query not in query_to_id:
            query_id = str(len(query_to_id))
            query_to_id[query] = query_id
            queries[query_id] = query
        relevant_docs[query_to_id[query]].add(reverse_corpus[ex[pos_key]])

    return queries, corpus, {key: set(value) for key, value in relevant_docs.items()}


def evaluate_model(
    model: SentenceTransformer,
    dataset: Dataset,
    modality: str,
    split_name: str = "val",
    batch_size: int = 32,
    log_predictions_table_name: str | None = None,
    output_dir: str | None = None,
    wandb_step: int | None = None,
):
    print(f"Evaluating {modality} retrieval on {split_name}...")
    results = {}

    query_embeddings = model.encode(
        dataset["anchor"], batch_size=batch_size, convert_to_tensor=True, show_progress_bar=True
    )
    positive_embeddings = encode_documents(model, dataset["positive"], modality, batch_size, True)
    negative_embeddings = encode_documents(model, dataset["negative"], modality, batch_size, True)

    pos_cosine_scores = torch.nn.functional.cosine_similarity(query_embeddings, positive_embeddings)
    neg_cosine_scores = torch.nn.functional.cosine_similarity(query_embeddings, negative_embeddings)
    is_triplet_correct = (pos_cosine_scores > neg_cosine_scores).float()

    results["avg_pos_cosine_sim"] = torch.mean(pos_cosine_scores).item()
    results["avg_neg_cosine_sim"] = torch.mean(neg_cosine_scores).item()
    results["manual_triplet_cosine_accuracy"] = torch.mean(is_triplet_correct).item()
    print(f"Average Positive Cosine Similarity: {results['avg_pos_cosine_sim']}")
    print(f"Average Negative Cosine Similarity: {results['avg_neg_cosine_sim']}")
    print(f"Manual Triplet Cosine Accuracy: {results['manual_triplet_cosine_accuracy']}")

    if "negative_example_source" in dataset.column_names:
        easy_mask = torch.tensor(
            [source == "random" for source in dataset["negative_example_source"]],
            device=neg_cosine_scores.device,
        )
        hard_mask = ~easy_mask
        if torch.any(easy_mask):
            results["avg_easy_neg_cosine_sim"] = torch.mean(neg_cosine_scores[easy_mask]).item()
            results["triplet_cosine_accuracy_easy"] = torch.mean(is_triplet_correct[easy_mask]).item()
            print(f"Easy Triplet Cosine Accuracy: {results['triplet_cosine_accuracy_easy']}")
        if torch.any(hard_mask):
            results["avg_hard_neg_cosine_sim"] = torch.mean(neg_cosine_scores[hard_mask]).item()
            results["triplet_cosine_accuracy_hard"] = torch.mean(is_triplet_correct[hard_mask]).item()
            print(f"Hard Triplet Cosine Accuracy: {results['triplet_cosine_accuracy_hard']}")

    queries, corpus, relevant_docs = prep_ds_for_ir_eval(dataset, "anchor", "positive", "negative")
    ks = [1, 5, 10, 50, 100, 1000]
    ks = sorted({min(k, max(1, len(corpus))) for k in ks})

    evaluator_cls = (
        InformationRetrievalEvaluator if modality == "text" else ImageCorpusInformationRetrievalEvaluator
    )
    ir_evaluator = evaluator_cls(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        mrr_at_k=ks,
        map_at_k=ks,
        precision_recall_at_k=ks,
        ndcg_at_k=ks,
        accuracy_at_k=ks,
        batch_size=batch_size,
        show_progress_bar=True,
        write_predictions=bool(log_predictions_table_name),
        name=split_name,
    )
    ir_results = ir_evaluator(model)
    print("Information Retrieval Evaluator:")
    print(ir_results)
    # ST prefixes its keys with the evaluator name and metric family, e.g.
    # 'val_cosine_accuracy@1'; strip both so keys read 'val/accuracy@1' after prefixing.
    results.update({
        key.replace(f"{split_name}_", "", 1).replace("cosine_", ""): value
        for key, value in ir_results.items()
    })

    prefixed_results = {f"{split_name}/{key}": value for key, value in results.items()}

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        metrics_path = os.path.join(output_dir, f"eval_{split_name}_metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(prefixed_results, f, indent=2, sort_keys=True)
            f.write("\n")
        print(f"Saved {split_name} metrics to {metrics_path}")

    if wandb.run is not None:
        # The final retrieval evaluator runs outside the HF trainer. Update both history
        # and summary so the metrics remain visible even with no later trainer logs.
        wandb.log(prefixed_results, step=wandb_step, commit=True)
        wandb.run.summary.update(prefixed_results)
        if output_dir is not None:
            wandb.save(metrics_path, policy="now")

    return results


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------

def prepare_dataset_for_trainer(dataset: Dataset, swap_pos_neg: bool = False) -> Dataset:
    columns = (["anchor", "positive", "negative"] if "anchor" in dataset.column_names
               else ["sentence_A", "sentence_B"])
    if "label" in dataset.column_names:
        columns.append("label")
    dataset = dataset.select_columns(columns)
    if swap_pos_neg:
        # MarginMSELoss reads columns positionally (query, positive, negative) and fits
        # sim(q, col2) - sim(q, col3) to the label, so swapping the column order flips the
        # sign of the predicted margin without touching the labels.
        assert {"anchor", "positive", "negative"} <= set(dataset.column_names), (
            f"Cannot swap positive/negative, columns are {dataset.column_names}"
        )
        reordered = ["anchor", "negative", "positive"]
        reordered += [column for column in dataset.column_names if column not in reordered]
        dataset = dataset.select_columns(reordered)
    return dataset


def drop_mined_negative(dataset: Dataset) -> Dataset:
    """(anchor, positive, negative) -> (anchor, positive), for plain infonce.

    MultipleNegativesRankingLoss pools every column after the anchor into one softmax, so
    keeping `negative` is what turns the standard objective into the hard-negative-mined one.
    The baseline must see in-batch negatives only, which means the column has to go before the
    trainer sees it. The evaluator reads raw_eval_dataset and still has its negatives.
    """
    assert {"anchor", "positive"} <= set(dataset.column_names), dataset.column_names
    return dataset.select_columns(["anchor", "positive"])


def is_usable_row(row) -> bool:
    """The row filter applied before splitting; mine_hard_negs.py applies the same one."""
    return row["positive"] != row["negative"] and bool(row["anchor"])


def seeded_query_split(unique_queries: List[str], seed: int):
    """80/10/10 split of unique anchors, deterministic in `seed` and in list order.

    Shared with mine_hard_negs.py so a mined dataset reproduces the exact train split of
    the dataset it was mined from.
    """
    if len(unique_queries) < 3:
        raise ValueError("Need at least 3 unique queries for train/eval/test split")
    train_queries, temp_queries = train_test_split(unique_queries, test_size=0.2, random_state=seed)
    eval_queries, test_queries = train_test_split(temp_queries, test_size=0.5, random_state=seed)
    return set(train_queries), set(eval_queries), set(test_queries)


def split_dataset(dataset: Dataset, seed: int):
    """Precomputed leakage-free `split` column when present, seeded query split otherwise."""
    if "split" in dataset.column_names:
        train_dataset = dataset.filter(lambda x: x["split"] == "train")
        eval_dataset = dataset.filter(lambda x: x["split"] == "validation")
        test_dataset = dataset.filter(lambda x: x["split"] == "test")
        aux_cols = [c for c in ("split",) if c in dataset.column_names]
        return (
            train_dataset.remove_columns(aux_cols),
            eval_dataset.remove_columns(aux_cols),
            test_dataset.remove_columns(aux_cols),
        )

    train_queries, eval_queries, test_queries = seeded_query_split(
        list(dict.fromkeys(dataset["anchor"])), seed)
    return (
        dataset.filter(lambda x: x["anchor"] in train_queries),
        dataset.filter(lambda x: x["anchor"] in eval_queries),
        dataset.filter(lambda x: x["anchor"] in test_queries),
    )


def select_query_fraction(dataset: Dataset, fraction: float, seed: int, split_name: str) -> Dataset:
    if not 0 < fraction <= 1:
        raise ValueError(f"train_fraction must be in (0, 1], got {fraction}")
    if fraction == 1:
        return dataset

    unique_queries = list(dict.fromkeys(dataset["anchor"]))
    selected_count = max(1, int(round(len(unique_queries) * fraction)))
    selected_queries, _ = train_test_split(unique_queries, train_size=selected_count, random_state=seed)
    selected_queries = set(selected_queries)
    selected = dataset.filter(lambda x: x["anchor"] in selected_queries)
    print(
        f"Using {len(selected)}/{len(dataset)} {split_name} examples "
        f"from {selected_count}/{len(unique_queries)} queries (fraction={fraction})"
    )
    return selected


def build_pair_dataset(dataset: Dataset, is_cosent: bool, tiered: bool = False,
                       binary: bool = False, graded: bool = False) -> Dataset:
    """(anchor, positive, negative[, label]) rows -> (sentence_A, sentence_B, label) pairs.

    Negative labels by style. cosent: 0 for every negative, so only the positive/negative
    split reaches the loss. ours-cosent (tiered): 0.5 for the mined hard negative, 0 for a
    random one -- CoSENT reads label order only, so this is exactly the three-rank ordering
    positive > hard > random and nothing more; no distance, V or easy is involved.
    classic-mse regresses the graded label 1 - d/V. mse (binary): 0 for every negative,
    the ungraded control of classic-mse.

    The CoSENT family scores every pair in a batch against every other, so the shared
    positive is emitted from the hard row only; CosineSimilarityLoss scores each pair
    independently and keeps both copies.
    """
    dedup_positive = is_cosent and "negative_example_source" in dataset.column_names

    def to_pairs(batch):
        n = len(batch["anchor"])
        sources = batch["negative_example_source"]
        if graded:
            distances = batch['query_distance']
            if any(d is None or not 1 <= d <= DEFAULT_MAX_DISTANCE
                   for d, source in zip(distances, sources) if source != 'random'):
                raise ValueError('Graded CoSENT requires measured distances in 1..max_distance')
            neg_labels = [0.0 if source == 'random' else DEFAULT_MAX_DISTANCE + 1 - d
                          for d, source in zip(distances, sources)]
        elif tiered:
            neg_labels = [0.0 if source == "random" else 0.5 for source in sources]
        elif is_cosent or binary:
            neg_labels = [0.0] * n
        else:
            neg_labels = [1.0 - l for l in batch["label"]]
        anchors, others, labels = [], [], []
        for anchor, positive, negative, neg_label, source in zip(
            batch["anchor"], batch["positive"], batch["negative"], neg_labels, sources
        ):
            if not (dedup_positive and source == "random"):
                anchors.append(anchor)
                others.append(positive)
                labels.append(float(DEFAULT_MAX_DISTANCE + 1) if graded else 1.0)
            anchors.append(anchor)
            others.append(negative)
            labels.append(neg_label)
        return {"sentence_A": anchors, "sentence_B": others, "label": labels}

    return dataset.map(to_pairs, batched=True, remove_columns=dataset.column_names)


def build_loss(model: SentenceTransformer, training_style: str, easy_label: float | None = None,
               batch_size: int | None = None, max_conditions: int | None = None,
               hard_label: float | None = None, alpha: float = 1.0,
               variant: int | None = None, mean_distance: float | None = None,
               normalizer: float | None = None):
    if training_style in (*BF16_GRADED_STYLES, *BF16_BASELINE_STYLES):
        return BF16V12Loss(model, alpha=alpha, V=normalizer,
                           baseline=training_style in BF16_BASELINE_STYLES,
                           scale=20.0 if training_style in (SCALED_STYLE, SCALED_BASELINE_STYLE) else 1.0)
    if training_style == SIGNED_STYLE:
        return SignedV12Loss(model, alpha, normalizer)
    if training_style == INBATCH_STYLE:
        return InBatchInfoNCELoss(model)
    if training_style == ALPHA_STYLE:
        return AlphaInfoNCELoss(model, variant, alpha, mean_distance)
    if training_style in FLAG_BASES:
        if hard_label is None:
            raise ValueError('Hard/easy controls require a fixed hard label')
        base = build_loss(model, FLAG_BASES[training_style], easy_label, batch_size)
        return FixedHardDistanceLoss(base, hard_label, packed=training_style == 'infonce-v18-flag')
    if training_style == V18_STYLE:
        return CleanInfoNCELoss(model, 18)
    if training_style == GRADED_COSENT:
        return losses.CoSENTLoss(model=model)
    if training_style == COUNT_STYLE:
        if max_conditions is None:
            raise ValueError('Count InfoNCE needs the maximum query condition count')
        return CountInfoNCELoss(model, max_conditions)
    if training_style in VARIANT_STYLES:
        return ExperimentalInfoNCELoss(model, int(training_style.rsplit('v', 1)[1]))
    if training_style == TrainingStyle.INFONCE_DCL.value:
        return ExperimentalInfoNCELoss(model, 'dcl')
    if training_style == TrainingStyle.INFONCE_FP32.value:
        return ExperimentalInfoNCELoss(model, 'binary')
    if training_style == TrainingStyle.INFONCE_V3_FP32.value:
        return ExperimentalInfoNCELoss(model, 'v3')
    if training_style == TrainingStyle.BASELINE_TRIPLET.value:
        return losses.TripletLoss(
            model=model, distance_metric=losses.TripletDistanceMetric.COSINE, triplet_margin=0.2
        )
    if training_style in (TrainingStyle.INFONCE.value, TrainingStyle.INFONCE_MINED.value):
        # Cross-entropy over in-batch candidates. The loss object is the same for both;
        # what differs is how many columns reach it (see drop_mined_negative):
        #   infonce       (anchor, positive)           -> B candidates, all in-batch
        #   infonce-mined (anchor, positive, negative) -> 2B candidates, adding our labeled
        #                                                 hard negative for every row
        # Either way the target is one-hot, so this is ordering only, no graded signal.
        return losses.MultipleNegativesRankingLoss(model=model)
    if training_style == TrainingStyle.COSENT.value:
        # Baseline: binary pair labels, so every positive pair must outscore every
        # negative pair in the batch. No graded supervision.
        return losses.CoSENTLoss(model=model)
    if training_style == TrainingStyle.OURS_COSENT.value:
        # cosent with one more rank: positive > mined hard negative > random negative.
        # Same loss, same pairs, same batches; only the hard negative's label differs.
        return losses.CoSENTLoss(model=model)
    if training_style in (TrainingStyle.OURS_MSE.value, TrainingStyle.OURS_MSE_REVERSED.value):
        return losses.MarginMSELoss(model=model, similarity_fct=util.pairwise_cos_sim)
    if training_style == TrainingStyle.OURS_MSE_BATCHED.value:
        # ours-mse over the whole batch: every in-batch candidate is a comparison, the
        # cross-row ones targeted at the easy-negative label. See utils/graded_losses.py.
        return BatchGradedMarginMSELoss(model=model, easy_label=easy_label)
    if training_style == TrainingStyle.MSE_MINED.value:
        # ours-mse-batched's binary control: identical layout, weighting and batches; the
        # mined negative is just another non-positive. Differs in one target cell only.
        return BatchGradedMarginMSELoss(model=model, easy_label=easy_label, binary=True)
    # if training_style == TrainingStyle.OURS_INFONCE.value:
    #     # infonce-mined with soft targets: the own hard negative holds target mass
    #     # 1 - label instead of 0, row-normalized. See utils/graded_losses.py.
    #     return GradedInfoNCELoss(model=model, easy_label=easy_label)
    if training_style == TrainingStyle.INFONCE_OURS_V3.value:
        # Original graded InfoNCE: exp(-s * label) target mass gives the
        # intended cosine gap label = d/V. See utils/graded_losses.py.
        return GradedExponentialInfoNCELoss(model=model, easy_label=easy_label)
    if training_style == TrainingStyle.OURS_SIGLIP.value:
        # Per-pair sigmoid BCE: every in-batch cell fit to its own graded similarity
        # target, no softmax competition. See utils/graded_losses.py.
        return GradedSigLIPLoss(model=model, easy_label=easy_label)
    # if training_style == TrainingStyle.OURS_INFONCE_MARGIN.value:
    #     # infonce-mined plus distance-scheduled additive margins on the logits; the
    #     # target stays one-hot, so the ranking pressure is unchanged and the grading
    #     # only sets where each negative's push-down stops. See utils/graded_losses.py.
    #     return MarginInfoNCELoss(model=model, easy_label=easy_label)
    if training_style == TrainingStyle.SIGLIP_V3.value:
        # ours-siglip with the hard negative's target exp(-s * label) instead of 1 - label and
        # every other non-positive cell at 0: siglip-mined plus a graded own-negative cell,
        # the relation infonce-ours-v3 has to infonce-mined. See utils/graded_losses.py.
        return GradedSigLIPLoss(model=model, easy_label=easy_label, exponential=True, batch_size=batch_size)
    if training_style == TrainingStyle.SIGLIP_MINED.value:
        # ours-siglip's binary ablation: same layout, scale/bias and weighting, but
        # one-hot targets -- the mined negative is just 0, no graded signal.
        return GradedSigLIPLoss(model=model, easy_label=None, binary=True, batch_size=batch_size)
    if training_style in (TrainingStyle.CLASSIC_MSE.value, TrainingStyle.MSE.value):
        # Pairwise MSE of cos(q, x) onto the pair label. classic-mse's negatives carry the
        # graded label 1 - d/V, mse's carry 0 (see build_pair_dataset).
        return losses.CosineSimilarityLoss(model=model)
    raise ValueError(f"Invalid training style: {training_style}")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def parse_bool(value: str) -> bool:
    return str(value).lower() in ["true", "1", "t", "y", "yes"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", choices=["text", "multimodal"], required=True,
                        help="text: string documents; multimodal: image-path documents encoded with a vision tower")
    parser.add_argument("--dataset", type=str, default=None, help="Path to processed dataset directory")
    parser.add_argument("--query-kind", choices=["original", "synthetic", "rephrased"], default=None,
                        help="query column to train on: original = the real search query, synthetic = the generated conjunctive query, rephrased = the same constraints reworded")
    parser.add_argument("--use-synthetic-data", nargs="?", const=True, type=parse_bool, default=False,
                        help="Deprecated shorthand for --query-kind synthetic")
    parser.add_argument("--training-style", type=str, default=None,
                        choices=[style.value for style in TrainingStyle],
                        help=", ".join(style.value for style in TrainingStyle))
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--easy-negative-value", type=int, default=None)
    parser.add_argument("--unmeasured-negatives", type=str, default=None, choices=["refuse", "easy"],
                        help="graded styles: what to do with a retrieval-mined negative whose "
                             "query_distance was never measured -- refuse the dataset (default) "
                             "or label it at the easy-negative distance (mixed datasets)")
    parser.add_argument("--V", type=parse_normalizer, default=None)
    parser.add_argument('--alpha', type=float, default=None)
    parser.add_argument('--variant', type=int, choices=range(3, 19), default=None)
    parser.add_argument('--control', choices=('graded', 'mean'), default=None)
    parser.add_argument("--train-order", type=str, default=None, choices=["mined-first"],
                        help="mined-first: every batch of the queries whose hard negative is "
                             "retrieval-mined before any batch of the labeled ones, each epoch "
                             "(mix_hard_negs.py datasets); default: one shuffle over all rows")
    parser.add_argument("--note", type=str, default=None,
                        help="Free-form experiment tag; becomes part of the run name and output dir")
    parser.add_argument("--distance-transform", type=str, default=None,
                        choices=[transform.value for transform in DistanceTransform])
    parser.add_argument("--distance-transform-alpha", type=float, default=None)
    parser.add_argument("--wandb-project", type=str, default="Rec2Vec")
    parser.add_argument("--wandb-group", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--truncate-dim", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--num-train-epochs", type=int, default=None)
    parser.add_argument("--global-batch-size", type=int, default=None)
    parser.add_argument("--per-device-max-batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=None)
    parser.add_argument("--lr-scheduler-type", type=str, default=None)
    parser.add_argument("--bf16", type=parse_bool, default=None)
    parser.add_argument("--eval-strategy", type=str, default=None)
    parser.add_argument("--save-strategy", type=str, default=None)
    parser.add_argument("--save-total-limit", type=int, default=None)
    parser.add_argument("--logging-steps", type=int, default=None)
    parser.add_argument("--report-to", type=str, default=None)
    parser.add_argument("--log-predictions-table", type=str, default=None)
    parser.add_argument("--eval-only", action="store_true",
                        help="Evaluate the model on the requested split without training")
    parser.add_argument("--eval-split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="Fraction of training-split queries to keep")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42,
                        help="training seed (init, data order, dropout); the split stays on --split-seed")
    return parser.parse_args()


def load_config(args: argparse.Namespace, query_kind: str) -> Dict[str, Any]:
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config["model_name"] = args.model_name or DEFAULT_MODELS[args.modality]
    config["seed"] = args.seed
    config.setdefault("training_style", TrainingStyle.BASELINE_TRIPLET.value)
    config.setdefault("training_args", {})

    for key in ["dataset", "training_style", "wandb_project", "wandb_group",
                "easy_negative_value", "V", "note", "distance_transform", "distance_transform_alpha",
                "unmeasured_negatives", "train_order", "alpha", "variant", "control"]:
        value = getattr(args, key)
        if value is not None:
            config[key] = value

    if config["training_style"] in RETIRED_INFONCE_STYLES:
        raise ValueError(f"Retired InfoNCE style {config['training_style']}; use infonce-ours-v3")

    training_arg_keys = [
        "output_dir", "num_train_epochs", "global_batch_size", "per_device_max_batch_size",
        "learning_rate", "warmup_ratio", "lr_scheduler_type", "bf16",
        "eval_strategy", "save_strategy", "save_total_limit", "logging_steps", "report_to",
    ]
    for key in training_arg_keys:
        value = getattr(args, key)
        if value is not None:
            config["training_args"][key] = value

    if args.output_dir is None:
        # The run directory has to identify the dataset, otherwise two runs that differ
        # only by --dataset overwrite each other's checkpoints.
        config["training_args"]["output_dir"] = build_output_dir(
            config, modality=args.modality, query_kind=query_kind, extra=name_extras(config)
        )
    return config


class SeededTrainer(SentenceTransformerTrainer):
    """SentenceTransformerTrainer whose batch order follows --seed.

    sentence-transformers 6.0.1 seeds the shuffling generator with args.seed but builds the
    batch sampler without passing `seed`, so the sampler re-seeds that generator with its
    default 0 (+ epoch) on every __iter__: the batch order is the same for every seed, and
    only dropout varies between trials (nothing at all for CLIP). Passing args.seed through
    makes a trial differ in data order as well.

    `train_phases` (--train-order mined-first) is one phase number per train row; the train
    sampler then yields every phase-0 batch before any phase-1 batch, shuffled within a phase.
    The eval loader calls get_batch_sampler too, so the phases are applied by row count.
    """

    def __init__(self, *args, train_phases=None, image_hashes=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.train_phases = train_phases
        self.image_hashes = image_hashes

    def get_batch_sampler(self, dataset, batch_size, drop_last, valid_label_columns=None,
                          generator=None, seed=0):
        if self.image_hashes is not None:
            values = dataset.with_format(None).to_dict()
            for column in values:
                values[column] = [
                    "image:" + self.image_hashes[v] if isinstance(v, str) and v in self.image_hashes else v
                    for v in values[column]
                ]
            dataset = Dataset.from_dict(values)
        if self.train_phases is not None and len(dataset) == len(self.train_phases):
            return PhasedNoDuplicatesBatchSampler(
                dataset, batch_size=batch_size, drop_last=drop_last,
                valid_label_columns=valid_label_columns, generator=generator,
                seed=self.args.seed, phases=self.train_phases)
        return super().get_batch_sampler(dataset, batch_size=batch_size, drop_last=drop_last,
                                         valid_label_columns=valid_label_columns,
                                         generator=generator, seed=self.args.seed)


class PhasedNoDuplicatesBatchSampler(NoDuplicatesBatchSampler):
    """NoDuplicatesBatchSampler whose epoch is a sequence of phases.

    `phases[i]` is the phase of row i. Each epoch yields the batches of the lowest phase
    first, then the next, and so on; within a phase the rows are shuffled with the sampler's
    generator and batched under the no-duplicates rule exactly as the parent does. A phase
    whose last batch is short yields it short rather than mixing phases in one batch.
    """

    def __init__(self, *args, phases, **kwargs):
        super().__init__(*args, **kwargs)
        if len(phases) != len(self.dataset):
            raise ValueError(f"{len(phases)} phases for {len(self.dataset)} rows")
        self.phases = np.asarray(phases)
        if self.precompute_hashes:
            raise ValueError("precompute_hashes is not supported by the phased sampler")

    def __iter__(self):
        if self.generator and self.seed is not None:
            self.generator.manual_seed(self.seed + self.epoch)
        for phase in np.unique(self.phases):
            rows = np.flatnonzero(self.phases == phase)
            order = torch.randperm(len(rows), generator=self.generator).numpy()
            yield from self._batches(rows[order])

    def _batches(self, remaining):
        """The parent's greedy no-duplicates batching over one shuffled index array."""
        from sentence_transformers.base.sampler import _EXCLUDE_DATASET_COLUMNS, _sample_value_str

        def sample_values(index):
            return {_sample_value_str(value) for key, value in self.dataset[index].items()
                    if key not in _EXCLUDE_DATASET_COLUMNS}

        remaining = [int(i) for i in remaining]
        while remaining:
            batch_values = set()
            batch_indices = []
            deferred = []
            for index in remaining:
                if len(batch_indices) == self.batch_size:
                    deferred.append(index)
                    continue
                values = sample_values(index)
                if not values.isdisjoint(batch_values):
                    deferred.append(index)
                    continue
                batch_indices.append(index)
                batch_values.update(values)
            remaining = deferred
            if len(batch_indices) == self.batch_size or not self.drop_last:
                yield batch_indices


def name_extras(config: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "easy": config["easy_negative_value"] if "easy_negative_value" in config else None,
        "V": config["V"] if "V" in config else None,
        "transform": config["distance_transform"] if "distance_transform" in config else None,
        # --train-order mined-first: a curriculum, so the run name carries it.
        "order": config["train_order"] if "train_order" in config else None,
        "variant": config['variant'] if 'variant' in config else None,
        "alpha": config['alpha'] if 'alpha' in config else None,
        "control": config['control'] if 'control' in config else None,
        # 42 is the trainer default every earlier run used; those names carry no token.
        "seed": config["seed"] if config["seed"] != 42 else None,
        "note": config["note"] if "note" in config else None,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    # --query-kind supersedes --use-synthetic-data; the boolean is kept for older commands.
    query_kind = args.query_kind or ("synthetic" if args.use_synthetic_data else "original")
    config = load_config(args, query_kind)
    train_config = config["training_args"]
    training_style = config["training_style"]
    modality = args.modality

    os.environ["WANDB_LOG_MODEL"] = "false"
    is_main_process = int(os.environ["LOCAL_RANK"]) <= 0 if "LOCAL_RANK" in os.environ else True
    wandb_name = build_run_name(config, modality=modality, query_kind=query_kind, extra=name_extras(config))
    wandb_run_id = None
    if is_main_process:
        run = wandb.init(
            project=config["wandb_project"],
            group=config["wandb_group"] if "wandb_group" in config else None,
            name=wandb_name,
        )
        wandb_run_id = run.id

    print(f"Loading model: {config['model_name']}")
    model = SentenceTransformer(
        config["model_name"],
        trust_remote_code=(modality == "multimodal"),
        truncate_dim=args.truncate_dim,
    )

    print(f"Loading dataset from {config['dataset']}")
    dataset = load_from_disk(config["dataset"])
    if modality == "multimodal":
        from utils.image_split import verify_image_splits
        print(f"Verified image splits: {verify_image_splits(dataset)}")
    query_key = QUERY_COLUMNS[query_kind]
    if query_key not in dataset.column_names:
        raise ValueError(f"Requested query field '{query_key}' not found in columns: {dataset.column_names}")

    if training_style == COUNT_STYLE:
        if query_kind == 'original':
            raise ValueError('Count InfoNCE requires the generated conjunctive query')
        if any(key in config for key in ('V', 'easy_negative_value', 'distance_transform',
                                         'distance_transform_alpha', 'unmeasured_negatives')):
            raise ValueError('Count InfoNCE uses raw measured counts without distance transforms')
        dataset = pack_count_labels(dataset, config['dataset'])

    dataset = dataset.rename_column(query_key, "anchor")
    for column in QUERY_COLUMNS.values():
        if column in dataset.column_names:
            dataset = dataset.remove_columns([column])
    dataset = dataset.rename_column("positive_example", "positive")
    dataset = dataset.rename_column("negative_example", "negative")
    dataset = dataset.filter(is_usable_row)

    # Default matches the paper's main grid; the validation sweep selected V=40 on both
    # modalities (see paper.sh's ablation rows).
    V = config["V"] if "V" in config else 40
    if V == 0 or (V < 0 and training_style not in (SIGNED_STYLE, *BF16_GRADED_STYLES)):
        raise ValueError(f"V must be > 0, got {V}")
    # Easy negatives sit beyond the measured scale; to_training_labels enforces that.
    easy_negative_value = float(
        config["easy_negative_value"] if "easy_negative_value" in config
        else default_easy_negative_distance(DEFAULT_MAX_DISTANCE)
    )

    if training_style in (SIGNED_STYLE, *BF16_GRADED_STYLES):
        if 'alpha' not in config:
            raise ValueError('Signed v12 requires alpha')
        if any(key in config for key in ('distance_transform', 'distance_transform_alpha', 'unmeasured_negatives',
                                         'easy_negative_value', 'variant', 'control')):
            raise ValueError('Signed v12 uses raw distances and does not accept transformed-label settings')
        dataset = pack_raw_distance_labels(dataset)
    elif training_style == COUNT_STYLE:
        dataset = dataset.select_columns(['anchor', 'positive', 'negative', 'label',
                                          'negative_example_source', 'split'])
    elif training_style in TRIPLET_STYLES:
        cols_to_keep = ["anchor", "positive", "negative"]
        for column in ["query_distance", "negative_example_source", "split"]:
            if column in dataset.column_names:
                cols_to_keep.append(column)
        dataset = dataset.select_columns(cols_to_keep)
    elif training_style in LABELED_STYLES:
        dataset, label_stats = to_training_labels(
            dataset,
            V=V,
            easy_negative_distance=easy_negative_value,
            transform=config["distance_transform"] if "distance_transform" in config else DistanceTransform.LINEAR.value,
            transform_alpha=float(config["distance_transform_alpha"]) if "distance_transform_alpha" in config else 5.0,
            # mse-mined targets every non-positive at easy_label and never reads the label
            # column, so a retrieval-mined negative with no measured distance is labeled
            # at easy_label there. Every graded style refuses such rows unless
            # --unmeasured-negatives easy asks for the same labeling (mix_hard_negs.py
            # datasets: the mined half then trains one-hot, like a random row).
            unmeasured_as_easy=training_style == TrainingStyle.MSE_MINED.value
            or ("unmeasured_negatives" in config and config["unmeasured_negatives"] == "easy"),
        )
        # InfoNCE v3 and SigLIP v3 recover "this row's negative is random" by
        # comparing the label to easy_label. With easy at the top of
        # the measured scale the two are equal, so the most distant hard negatives would
        # be silently retargeted to easy_weight. Every other graded loss only fills
        # cross-row cells with easy_label and is unaffected.
        if label_stats["easy_collides"] and training_style in (
                TrainingStyle.INFONCE_OURS_V3.value,
                TrainingStyle.SIGLIP_V3.value):
            raise ValueError(
                f"training-style {training_style} cannot use easy_negative_value="
                f"{easy_negative_value}: it equals the largest measured hard-negative "
                f"distance ({label_stats['max_hard_distance']}), and this loss identifies "
                "random negatives by label equality, so those hard negatives would be "
                "treated as random. Use easy_negative_value > "
                f"{label_stats['max_hard_distance']}, or a different training style.")
        dataset = dataset.cast_column("label", Value("float"))
        label_min, label_max = min(dataset["label"]), max(dataset["label"])
        assert 0.0 <= label_min and label_max <= 1.0, (label_min, label_max)
    else:
        raise ValueError(f"Invalid training style: {training_style}")

    train_dataset, eval_dataset, test_dataset = split_dataset(dataset, seed=args.split_seed)
    train_dataset = select_query_fraction(train_dataset, args.train_fraction, args.split_seed, "train")
    print(f"Dataset loaded: {len(train_dataset)} train, {len(eval_dataset)} eval, {len(test_dataset)} test examples")

    raw_eval_dataset = eval_dataset
    eval_batch_size = int(train_config["per_device_max_batch_size"])

    if args.eval_only:
        selected = {"train": train_dataset, "val": eval_dataset, "test": test_dataset}[args.eval_split]
        evaluate_model(
            model,
            selected,
            modality=modality,
            split_name=args.eval_split,
            batch_size=eval_batch_size,
            log_predictions_table_name=args.log_predictions_table,
            output_dir=train_config["output_dir"],
        )
        if wandb.run is not None:
            wandb.finish()
        return

    # --train-order mined-first: phase 0 is every row of a query whose hard negative is
    # retrieval-mined (its random-negative twin included), phase 1 the rest. Read before
    # prepare_dataset_for_trainer drops the source column; row order is preserved after it.
    train_phases = None
    if "train_order" in config:
        if training_style in PAIR_STYLES:
            raise ValueError("--train-order is not supported for the pair styles")
        sources = train_dataset["negative_example_source"]
        anchors = train_dataset["anchor"]
        mined_anchors = {a for a, src in zip(anchors, sources) if src == MINED_NEGATIVE_SOURCE}
        if not mined_anchors:
            raise ValueError("--train-order mined-first: no retrieval-mined negatives in the train split")
        train_phases = [0 if a in mined_anchors else 1 for a in anchors]
        if len(eval_dataset) == len(train_dataset):
            raise ValueError("eval and train splits have the same row count; the phased "
                             "sampler tells them apart by length")
        print(f"Train order mined-first: {train_phases.count(0):,} rows in phase 0 (mined), "
              f"{train_phases.count(1):,} in phase 1 (labeled)")

    if training_style in PAIR_STYLES:
        is_cosent = training_style in (TrainingStyle.COSENT.value, TrainingStyle.OURS_COSENT.value, GRADED_COSENT)
        tiered = training_style == TrainingStyle.OURS_COSENT.value
        binary = training_style == TrainingStyle.MSE.value
        train_dataset = build_pair_dataset(train_dataset, is_cosent, tiered, binary, graded=training_style == GRADED_COSENT)
        eval_dataset = build_pair_dataset(eval_dataset, is_cosent, tiered, binary, graded=training_style == GRADED_COSENT)

    cuda_count = max(1, torch.cuda.device_count())
    per_device_train_batch_size = min(
        train_config["per_device_max_batch_size"],
        train_config["global_batch_size"] // cuda_count,
    )

    easy_label = transform_normalized_distance(
        easy_negative_value / V,
        config["distance_transform"] if "distance_transform" in config else DistanceTransform.LINEAR.value,
        float(config["distance_transform_alpha"]) if "distance_transform_alpha" in config else 5.0,
    )
    max_conditions = (max(row[1] for row in train_dataset['label'])
                      if training_style == COUNT_STYLE else None)
    if training_style == COUNT_STYLE and any(row[1] > max_conditions for row in eval_dataset['label']):
        raise ValueError('Validation query condition count exceeds the training support')
    mean_distance = None
    if training_style == ALPHA_STYLE:
        if not all(key in config for key in ('alpha', 'variant', 'control')):
            raise ValueError('Alpha InfoNCE requires alpha, variant, and control')
        if config['control'] == 'mean':
            measured_labels = [label for label, source in zip(train_dataset['label'], train_dataset['negative_example_source'])
                               if source != 'random']
            mean_distance = sum(measured_labels) / len(measured_labels)
    loss = build_loss(model, training_style, easy_label=easy_label,
                      batch_size=per_device_train_batch_size, max_conditions=max_conditions,
                      hard_label=transform_normalized_distance(1.0 / V,
                          config["distance_transform"] if "distance_transform" in config else "linear"),
                      alpha=config['alpha'] if 'alpha' in config else 1.0,
                      variant=config['variant'] if 'variant' in config else None,
                      mean_distance=mean_distance, normalizer=V)
    gradient_accumulation_steps = train_config["global_batch_size"] // (per_device_train_batch_size * cuda_count)
    if per_device_train_batch_size * cuda_count * gradient_accumulation_steps != train_config["global_batch_size"]:
        raise ValueError(
            f"global_batch_size {train_config['global_batch_size']} is not divisible by "
            f"per-device batch {per_device_train_batch_size} x {cuda_count} device(s)"
        )
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be >= 1")

    # The sampler is a function of the training style, not a knob. Every in-batch-negative
    # loss (infonce family, batch-wide graded losses) mislabels a duplicate: the dataset has
    # two rows per query (hard + random negative), and a batch holding both would present the
    # twin's identical positive as a negative with target 0. NO_DUPLICATES prevents that.
    # CoSENT is the one exception: after to_pairs an anchor appears in both its positive and
    # its negative pair, and NO_DUPLICATES would admit only one of the two per batch.
    if training_style in (TrainingStyle.COSENT.value, TrainingStyle.OURS_COSENT.value, GRADED_COSENT):
        batch_sampler = BatchSamplers.BATCH_SAMPLER
    else:
        batch_sampler = BatchSamplers.NO_DUPLICATES

    image_workers = int(os.environ["IMAGE_DATALOADER_WORKERS"]) if "IMAGE_DATALOADER_WORKERS" in os.environ else 4
    if modality != "multimodal":
        image_workers = 0
    training_args = SentenceTransformerTrainingArguments(
        output_dir=train_config["output_dir"],
        num_train_epochs=train_config["num_train_epochs"],
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=train_config["learning_rate"],
        warmup_ratio=train_config["warmup_ratio"],
        lr_scheduler_type=train_config["lr_scheduler_type"],
        bf16=train_config["bf16"],
        batch_sampler=batch_sampler,
        eval_strategy=train_config["eval_strategy"],
        save_strategy=train_config["save_strategy"],
        save_total_limit=train_config["save_total_limit"],
        logging_steps=train_config["logging_steps"],
        report_to=train_config["report_to"],
        seed=config["seed"],
        data_seed=config["seed"],
        dataloader_num_workers=image_workers,
        dataloader_persistent_workers=image_workers > 0,
    )

    if training_style in (*PACKED_STYLES, *FLAG_BASES, V18_STYLE, ALPHA_STYLE):
        train_dataset = pack_distance_labels(train_dataset)
        eval_dataset = pack_distance_labels(eval_dataset)

    swap_pos_neg = training_style == TrainingStyle.OURS_MSE_REVERSED.value
    train_dataset_for_trainer = prepare_dataset_for_trainer(train_dataset, swap_pos_neg=swap_pos_neg)
    eval_dataset_for_trainer = prepare_dataset_for_trainer(eval_dataset, swap_pos_neg=swap_pos_neg)

    if training_style == TrainingStyle.INFONCE.value:
        train_dataset_for_trainer = drop_mined_negative(train_dataset_for_trainer)
        eval_dataset_for_trainer = drop_mined_negative(eval_dataset_for_trainer)

    if modality == "multimodal":
        if training_style in PAIR_STYLES:
            image_columns = ["sentence_B"]
        elif training_style == TrainingStyle.INFONCE.value:
            image_columns = ["positive"]
        else:
            image_columns = ["positive", "negative"]
        train_dataset_for_trainer = add_image_transform(train_dataset_for_trainer, image_columns)
        eval_dataset_for_trainer = add_image_transform(eval_dataset_for_trainer, image_columns)
        # SentenceTransformers tries to auto-build text-only model-card widgets from the
        # transformed dataset; PIL values under a string-like schema crash widget generation.
        if getattr(model, "model_card_data", None) is not None and not model.model_card_data.widget:
            model.model_card_data.widget = [{"text": "multimodal image retrieval"}]

    print(f"Trainer train dataset columns: {train_dataset_for_trainer.column_names}")
    print(f"Trainer eval dataset columns: {eval_dataset_for_trainer.column_names}")
    print(f"Final evaluator dataset columns (val): {raw_eval_dataset.column_names}")

    image_hashes = None
    hash_path = os.path.join(config["dataset"], "image_hashes.json")
    if modality == "multimodal" and os.path.isfile(hash_path):
        with open(hash_path) as handle:
            image_hashes = json.load(handle)

    trainer = SeededTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset_for_trainer,
        eval_dataset=eval_dataset_for_trainer,
        loss=loss,
        train_phases=train_phases,
        image_hashes=image_hashes,
    )
    if training_style == COUNT_STYLE and is_main_process:
        os.makedirs(train_config['output_dir'], exist_ok=True)
        with open(os.path.join(train_config['output_dir'], 'count_model_initial.json'), 'w') as handle:
            json.dump(loss.count_model.metadata(), handle, indent=2)
    if training_style == ALPHA_STYLE and is_main_process:
        os.makedirs(train_config['output_dir'], exist_ok=True)
        with open(os.path.join(train_config['output_dir'], 'alpha_loss.json'), 'w') as handle:
            json.dump(dict(variant=config['variant'], alpha=config['alpha'], control=config['control'],
                           V=V, mean_distance=mean_distance, scale=loss.scale), handle, indent=2)
    if training_style == SIGNED_STYLE and is_main_process:
        os.makedirs(train_config['output_dir'], exist_ok=True)
        with open(os.path.join(train_config['output_dir'], 'signed_v12_loss.json'), 'w') as handle:
            json.dump(dict(alpha=config['alpha'], V=V, score_scale=loss.scale,
                           offset='sign(V) * alpha * log1p(raw_distance / abs(V))',
                           raw_distances=True), handle, indent=2)
    if training_style in (*BF16_GRADED_STYLES, *BF16_BASELINE_STYLES) and is_main_process:
        if not train_config['bf16']:
            raise ValueError('Bf16 loss experiments require bf16 encoder training')
        os.makedirs(train_config['output_dir'], exist_ok=True)
        with open(os.path.join(train_config['output_dir'], 'unit_bf16_loss.json'), 'w') as handle:
            json.dump(loss.metadata(), handle, indent=2)
    trainer.train()

    if is_main_process:
        if wandb.run is None and wandb_run_id is not None:
            wandb.init(
                project=config["wandb_project"],
                group=config["wandb_group"] if "wandb_group" in config else None,
                name=wandb_name,
                id=wandb_run_id,
                resume="allow",
            )
        # Save before evaluating: a crash in the val evaluation must not discard a
        # completed training run.
        model.save_pretrained(os.path.join(train_config["output_dir"], "final"))
        if training_style == COUNT_STYLE:
            torch.save(loss.count_model.state_dict(),
                       os.path.join(train_config['output_dir'], 'final', 'count_model.pt'))
            with open(os.path.join(train_config['output_dir'], 'final', 'count_model.json'), 'w') as handle:
                json.dump(loss.count_model.metadata(), handle, indent=2)
        evaluate_model(
            model,
            raw_eval_dataset,
            modality=modality,
            split_name="val",
            batch_size=eval_batch_size,
            log_predictions_table_name=args.log_predictions_table,
            output_dir=train_config["output_dir"],
            wandb_step=trainer.state.global_step + 1,
        )
        if wandb.run is not None:
            wandb.finish()


if __name__ == "__main__":
    main()
