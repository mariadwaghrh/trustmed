# D:\Trustmed\src\benchmark_a\evaluate\score_pairs.py
"""
Evaluation 1 — runs the NLI cross-encoder on every Benchmark A pair and saves the raw logits.

We save the logits (not the probabilities) because temperature scaling is done later, on dev only (§3.13.3).
The premise goes through the same normalize_leaflet_chunk the system uses at run time, and the claim through the same
decomposer.to_hypothesis (imperatives → statements), so that we measure the system itself.

For each pair it also records the number of tokens (to confirm there is no truncation) and the latency (to choose the checkpoint).

Usage:
  python src/benchmark_a/evaluate/score_pairs.py --model base
  python src/benchmark_a/evaluate/score_pairs.py --model small
"""
import argparse
import os
import time

import torch

from common import MODELS, RESULTS_DIR, SPLIT_PATH, model_slug, read_csv, write_csv

FIELDS = ["item_id", "split", "fold", "gold_label", "intended_label", "construction", "category",
          "medicine", "hypothesis", "logit_entailment", "logit_contradiction", "logit_neutral",
          "pair_tokens", "truncated", "latency_sec"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="base", help="base | small | a full checkpoint name")
    ap.add_argument("--split-file", default=SPLIT_PATH)
    ap.add_argument("--results-dir", default=RESULTS_DIR)
    ap.add_argument("--max-length", type=int, default=512)
    args = ap.parse_args()

    from guardrail import NLIGuardrail, normalize_leaflet_chunk  # slow to load, so after argparse

    items = read_csv(args.split_file)
    g = NLIGuardrail(model_name=MODELS.get(args.model, args.model))
    order = [g.label_map["entailment"], g.label_map["contradiction"], g.label_map["neutral"]]
    torch.manual_seed(42)

    rows = []
    t_all = time.perf_counter()
    for i, it in enumerate(items, 1):
        premise = normalize_leaflet_chunk(it["evidence"], it.get("medicine", ""))
        # What the system does before the NLI model: an imperative becomes a statement ("Do not take X" → "You should not take X")
        hypothesis = g.decomposer.to_hypothesis(it["claim"])
        full = g.tokenizer(premise, hypothesis, truncation=False)["input_ids"]
        t0 = time.perf_counter()
        feats = g.tokenizer(premise, hypothesis, truncation=True, max_length=args.max_length,
                            return_tensors="pt")
        with torch.no_grad():
            logits = g.model(**feats).logits[0]
        lat = time.perf_counter() - t0
        rows.append({
            **{k: it.get(k, "") for k in ["item_id", "split", "fold", "gold_label", "intended_label",
                                          "construction", "category", "medicine"]},
            "hypothesis": hypothesis,
            "logit_entailment": f"{float(logits[order[0]]):.6f}",
            "logit_contradiction": f"{float(logits[order[1]]):.6f}",
            "logit_neutral": f"{float(logits[order[2]]):.6f}",
            "pair_tokens": len(full),
            "truncated": "y" if len(full) > args.max_length else "",
            "latency_sec": f"{lat:.4f}",
        })
        if i % 50 == 0:
            print(f"  {i}/{len(items)}")

    out = os.path.join(args.results_dir, f"scores_{model_slug(args.model)}.csv")
    write_csv(out, rows, FIELDS)
    lats = sorted(float(r["latency_sec"]) for r in rows)
    n_trunc = sum(r["truncated"] == "y" for r in rows)
    print(f"\n📄 {out}")
    print(f"   {len(rows)} pairs | latency/pair: median {lats[len(lats)//2]:.3f}s, "
          f"p95 {lats[int(len(lats)*0.95)-1]:.3f}s | total {time.perf_counter()-t_all:.0f}s")
    print(f"   id2label: {g.label_map} | truncated: {n_trunc}" + (" ⚠️" if n_trunc else " ✅"))


if __name__ == "__main__":
    main()
