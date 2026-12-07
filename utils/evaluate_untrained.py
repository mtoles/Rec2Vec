"""Evaluate pretrained checkpoints on the saved Table 2 evaluation populations."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "text": "sentence-transformers/all-mpnet-base-v2",
    "multimodal": "sentence-transformers/clip-ViT-B-32",
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def verify_population(reference, prediction):
    corpus_hash = hashlib.sha256((reference / "corpus.jsonl").read_bytes()).hexdigest()
    if hashlib.sha256((prediction / "corpus.jsonl").read_bytes()).hexdigest() != corpus_hash:
        raise ValueError(f"Retrieval corpus differs from Table 2: {prediction}")
    fields = ["query_id", "query", "positive_corpus_ids"]
    expected = [[row[key] for key in fields] for row in read_jsonl(reference / "queries.jsonl")]
    actual = [[row[key] for key in fields] for row in read_jsonl(prediction / "queries.jsonl")]
    if actual != expected:
        raise ValueError(f"Queries or relevant documents differ from Table 2: {prediction}")
    if (reference / "triplets.jsonl").exists():
        fields = ["query_id", "positive_corpus_id", "negative_corpus_id"]
        expected_pairs = [[row[key] for key in fields] for row in read_jsonl(reference / "triplets.jsonl")]
        actual_pairs = [[row[key] for key in fields] for row in read_jsonl(prediction / "triplets.jsonl")]
        if actual_pairs != expected_pairs:
            raise ValueError(f"Evaluation pairs differ from Table 2: {prediction}")
    return {"corpus_sha256": corpus_hash, "queries": len(actual), "population_matches": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    references = json.loads((ROOT / "analysis/probe_models.json").read_text())
    jobs = []
    for modality, checkpoint in MODELS.items():
        reference = Path(references[f"infonce-baseline-{modality}"][0])
        for subdir in ["preds", "preds_human"]:
            saved = json.loads((reference / subdir / "meta.json").read_text())
            job_args = dict(saved["args"], model_path=checkpoint, run_dir=str(output / modality))
            command = [sys.executable, "-B", "-u", str(ROOT / "test.py")]
            for key, value in job_args.items():
                if value is not None:
                    command.extend(["--" + key.replace("_", "-"), str(value)])
            jobs.append({"modality": modality, "subdir": subdir, "reference": str(reference / subdir),
                         "args": job_args, "command": command})
    manifest = {"created_at": datetime.now(timezone.utc).isoformat(), "jobs": jobs,
                "code_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                for name in ["test.py", "train.py", "utils/test_inference.py",
                                             "utils/evaluate_untrained.py"]}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results = []
    for job in jobs:
        print(json.dumps({"running": job["modality"] + "/" + job["subdir"]}), flush=True)
        log = output / (job["modality"] + "_" + job["subdir"] + ".log")
        with log.open("w") as handle:
            subprocess.run(job["command"], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
        prediction = Path(job["args"]["run_dir"]) / job["subdir"]
        audit = verify_population(Path(job["reference"]), prediction)
        saved = json.loads((prediction / "meta.json").read_text())
        cutoff = 5 if job["modality"] == "text" else 20
        result = {"modality": job["modality"], "subdir": job["subdir"],
                  "model": job["args"]["model_path"], "prediction_dir": str(prediction),
                  "reference_dir": job["reference"], "cutoff": cutoff,
                  "recall": saved["metrics"][f"recall@{cutoff}"], "n_corpus": saved["n_corpus"],
                  **audit}
        results.append(result)
        (output / "progress.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
