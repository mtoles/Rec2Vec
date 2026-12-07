"""Publish untrained recall after checking the saved Table 2 populations."""

import json
import math
from pathlib import Path

from utils.evaluate_untrained import MODELS, read_jsonl, verify_population


def add_untrained_row(table_path, summary_path):
    results = json.loads(Path(summary_path).read_text())
    scores = {}
    for result in results:
        prediction = Path(result["prediction_dir"])
        verify_population(Path(result["reference_dir"]), prediction)
        meta = json.loads((prediction / "meta.json").read_text())
        modality, subdir = result["modality"], result["subdir"]
        cutoff = 5 if modality == "text" else 20
        if meta["args"]["model_path"] != MODELS[modality] or result["cutoff"] != cutoff:
            raise ValueError(f"Unexpected model or cutoff: {prediction}")
        queries = read_jsonl(prediction / "queries.jsonl")
        recalls = []
        for query in queries:
            relevant = set(query["positive_corpus_ids"])
            retrieved = {item[0] for item in query["top_k"][:cutoff]}
            recalls.append(len(relevant & retrieved) / len(relevant))
        recall = sum(recalls) / len(recalls)
        if not math.isclose(recall, result["recall"], abs_tol=1e-12):
            raise ValueError(f"Summary differs from saved rankings: {prediction}")
        key = modality, subdir
        if key in scores:
            raise ValueError(f"Duplicate untrained result: {key}")
        scores[key] = recall
    columns = [(modality, subdir) for subdir in ["preds", "preds_human"]
               for modality in ["text", "multimodal"]]
    if set(scores) != set(columns):
        raise ValueError("Four untrained evaluations are required for Table 2")
    cells = [r"\textcolor{black}{" + f"{scores[key]:.3f}" + "}" for key in columns]
    block = "\n".join([
        "    % BEGIN UNTRAINED BASELINE",
        r"    \textcolor{black}{--} & \textcolor{black}{Untrained} & " + " & ".join(cells) + r" \\",
        r"    \multicolumn{6}{l}{\textcolor{red}{Untrained: original pretrained checkpoints; no task fine-tuning or seed range.}} \\",
        r"    \midrule",
        "    % END UNTRAINED BASELINE",
    ]) + "\n"
    path = Path(table_path)
    table = path.read_text()
    begin, end = "    % BEGIN UNTRAINED BASELINE\n", "    % END UNTRAINED BASELINE\n"
    if begin in table:
        before, remainder = table.split(begin, 1)
        _, after = remainder.split(end, 1)
        table = before + block + after
    else:
        separator = "    \\midrule\n"
        if separator not in table:
            raise ValueError("Table 2 header separator is missing")
        table = table.replace(separator, separator + block, 1)
    path.write_text(table)
    print(f"Updated {path}: " + ", ".join(f"{scores[key]:.6f}" for key in columns))
    return results
