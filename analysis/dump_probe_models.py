"""Write the run dir behind every synthetic point of the main results figure.

analysis.ipynb section 3 decides which run answers each (family, group) cell, through
SELECTED / NV_SELECTED / MIXED_SELECTED and the row helpers. Rather than restate those
choices, this execs the notebook's cells and calls the figure's own `role_trials`, then
resolves each trial back to its run dir. analysis/pca_attr_plot.py reads the result, so the
probe and the figure cannot disagree about which checkpoint is which point.

    python analysis/dump_probe_models.py   ->   analysis/probe_models.json
"""
import json, os, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
os.chdir("/home/mtoles_google_com/Rec2Vec")
sys.path.insert(0, ".")
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: None
nb = json.load(open("analysis.ipynb"))
g = {"__name__": "__main__", "display": lambda *a, **k: None}
# Every code cell up to the one defining `role_trials` (Figure 2a), minus the human refresh
# cell, whose inputs the later cells check for staleness on their own.
for i, cell in enumerate(nb["cells"]):
    source = "".join(cell["source"])
    if cell["cell_type"] != "code" or "analysis/refresh_human.py" in source:
        continue
    exec(compile(source, f"cell{i}", "exec"), g)
    if "def role_trials(" in source:
        break

kind = g["PLOT_KINDS"][0]
runs = g["runs"]
print("runs columns:", list(runs.columns))
KEYS = ["modality", "style", "query_kind", "rephrase", "V", "easy", "negs", "mining",
        "order", "seed"]
print("join keys:", KEYS)


# V and easy are NaN for the styles with no such axis (cosent), and a NaN key never matches
# itself in a merge, so both sides are filled with a sentinel first.
def keyed(frame, train_kind_as_query_kind=False):
    """The join columns as plain strings, NaN included, so every key compares by value."""
    frame = frame.copy()
    if train_kind_as_query_kind:
        frame["query_kind"] = frame["train_kind"]
    out = frame[KEYS].astype(object).where(frame[KEYS].notna(), "-")
    return out.astype(str)


runs_keyed = pd.concat([keyed(runs), runs[["run_dir"]]], axis=1)


def run_dirs_for(trials):
    """run_dir of every run behind these trials, matched on the condition columns."""
    left = keyed(trials, train_kind_as_query_kind=True)
    merged = left.merge(runs_keyed, on=KEYS, how="left")
    if merged["run_dir"].isna().any():
        bad = merged[merged["run_dir"].isna()]
        print("UNMATCHED trial rows:")
        for _, r in bad.iterrows():
            print("   ", dict(r[KEYS]))
        cand = runs_keyed[(runs_keyed["style"] == bad.iloc[0]["style"])
                          & (runs_keyed["modality"] == bad.iloc[0]["modality"])]
        print("candidates with that style/modality:")
        for _, r in cand.iterrows():
            print("   ", dict(r[KEYS]))
        raise SystemExit(1)
    return sorted(merged["run_dir"])
manifest = {}
for family in g["FAMILY_ORDER"]:
    pair = g["PROTOCOL"][family]
    for role in g["ROLE_MARKER"]:
        for modality in ("text", "multimodal"):
            trials = g["role_trials"](pair, role, modality, kind)
            if trials is None:
                print(f"MISSING {family}-{role} {modality}")
                continue

            manifest[f"{family}-{role}-{modality}"] = run_dirs_for(trials)
out = "analysis/probe_models.json"
json.dump(manifest, open(out, "w"), indent=1)
print(f"wrote {out}: {len(manifest)} points, "
      f"{sum(len(v) for v in manifest.values())} run dirs")
for k, v in manifest.items():
    if k.endswith("-text"):
        print(f"  {k:32s} {len(v)} seeds")
