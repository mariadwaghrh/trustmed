# D:\Trustmed\src\benchmark_a\evaluate\common.py
"""Paths and file reading shared by the Benchmark A evaluation scripts."""
import csv
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

# The Windows console (cp1252) cannot print emoji or Arabic
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

SPLIT_PATH = os.path.join(ROOT, "data", "benchmarks", "benchmark_a", "benchmark_a_split.csv")
RESULTS_DIR = os.path.join(ROOT, "data", "benchmarks", "benchmark_a", "results")

MODELS = {
    "base": "cross-encoder/nli-deberta-v3-base",
    "small": "cross-encoder/nli-deberta-v3-small",
}


def model_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", MODELS.get(name, name).lower()).strip("-")


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_scored(results_dir: str, model: str, split: str):
    """Returns (items, logits[n,3], gold) for one side (dev or test) from the scores file."""
    import numpy as np
    path = os.path.join(results_dir, f"scores_{model_slug(model)}.csv")
    if not os.path.exists(path):
        raise SystemExit(f"⛔ no scores for {model}: run score_pairs.py --model {model} first")
    rows = [r for r in read_csv(path) if r["split"] == split]
    logits = np.array([[float(r["logit_entailment"]), float(r["logit_contradiction"]),
                        float(r["logit_neutral"])] for r in rows])
    return rows, logits, [r["gold_label"] for r in rows]
