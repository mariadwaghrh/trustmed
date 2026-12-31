# D:\Trustmed\src\audit\provenance.py
"""
Where every benchmark item comes from, and whether any item crosses the dev/test line (audit items AUD-04, AUD-07).

Benchmark A pairs follow the leaflet their claim was written from (split_medicine). For seven entity-mismatch pairs
the evidence passage comes from another leaflet, so that passage may belong to the other split. This script:
  1. writes a row-level manifest of the 263 pairs: claim leaflet, evidence leaflet and chunk, the split of each,
     the Benchmark B answer a natural pair was taken from, and whether its passage or claim text also occurs in the
     other split;
  2. recomputes the Benchmark A test measures without the crossing or shared pairs, with the frozen selection
     (same T, tau_e, tau_c, saved logits; nothing is chosen again);
  3. repeats the dev selection rule on dev without the crossing dev pairs, to see if the chosen values would change
     (dev data only);
  4. writes the lineage of the 47 Benchmark C answers: B question -> claims -> where each claim came from (B answer,
     Llama fact, Benchmark A pair whose label was inherited) -> the five passages, and how its label was decided.
Read-only: it uses saved files and writes only into data/audit/.

  python src/audit/provenance.py
"""
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src", "benchmark_a", "evaluate"))
from metrics import classification_report, decide, fit_temperature, select_operating_point, softmax, sweep  # noqa: E402

BENCH = os.path.join(ROOT, "data", "benchmarks")
OUT = os.path.join(ROOT, "data", "audit")


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def norm(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def measures(rep):
    return {"n": rep["n"], "false_accept": round(rep["false_accept_rate"], 4), "false_reject": round(rep["false_reject_rate"], 4),
            "contradiction_recall": round(rep["contradiction_recall"], 4), "macro_f1": round(rep["macro_f1"], 4),
            "accuracy": round(rep["accuracy"], 4)}


def main():
    os.makedirs(OUT, exist_ok=True)
    pairs = read(os.path.join(BENCH, "benchmark_a", "benchmark_a_split.csv"))
    b_questions = {q["qid"]: q for q in read(os.path.join(BENCH, "benchmark_b", "questions.csv"))}
    natural_key = {r["row_id"]: r["claim_id"] for r in read(os.path.join(BENCH, "benchmark_a", "natural", "key.csv"))}

    # the split of each leaflet = the split of the pairs whose claim came from it
    side = defaultdict(set)
    for p in pairs:
        side[p["split_medicine"]].add(p["split"])
    assert all(len(s) == 1 for s in side.values()), "a leaflet is on both sides"
    side = {m: s.pop() for m, s in side.items()}
    b_side = defaultdict(set)
    for q in b_questions.values():
        b_side[q["medicine"]].add(q["split"])
    same_side_as_b = {m: (b_side.get(m) == {s}) for m, s in side.items() if m in b_side}

    chunks_by_split, claims_by_split = defaultdict(set), defaultdict(set)
    for p in pairs:
        chunks_by_split[p["split"]].add(p["chunk_id"])
        claims_by_split[p["split"]].add(norm(p["claim"]))

    manifest = []
    for p in pairs:
        other = "test" if p["split"] == "dev" else "dev"
        ev_side = side.get(p["medicine"], "not in A")
        src_claim = p["construction"].split(":", 1)[1] if p["construction"].startswith("natural:") else ""
        manifest.append({
            "item_id": p["item_id"], "split": p["split"], "fold": p["fold"], "group_id": p["group_id"],
            "construction": p["construction"], "gold_label": p["gold_label"],
            "claim_leaflet": p["split_medicine"], "evidence_leaflet": p["medicine"], "evidence_chunk": p["chunk_id"],
            "evidence_leaflet_split": ev_side,
            "crosses_split": ev_side != p["split"],
            "chunk_also_in_other_split": p["chunk_id"] in chunks_by_split[other],
            "claim_also_in_other_split": norm(p["claim"]) in claims_by_split[other],
            "from_b_claim": src_claim, "from_b_question": src_claim.split("-")[0] if src_claim else "",
            "b_question_split": b_questions[src_claim.split("-")[0]]["split"] if src_claim else "",
        })
    write(os.path.join(OUT, "a_pair_manifest.csv"), manifest)

    crossing = [m for m in manifest if m["crosses_split"]]
    shared = [m for m in manifest if m["chunk_also_in_other_split"] or m["claim_also_in_other_split"]]
    natural = [m for m in manifest if m["from_b_claim"]]

    # ---- test sensitivity under the frozen selection ----
    sel = json.load(open(os.path.join(BENCH, "benchmark_a", "results", "selection.json"), encoding="utf-8"))
    scores = read(os.path.join(BENCH, "benchmark_a", "results", "scores_cross-encoder-nli-deberta-v3-base.csv"))
    by_id = {r["item_id"]: r for r in scores}

    def report(ids):
        rows = [by_id[i] for i in ids]
        logits = np.array([[float(r["logit_entailment"]), float(r["logit_contradiction"]), float(r["logit_neutral"])] for r in rows])
        pred = decide(softmax(logits, sel["temperature"]), sel["tau_e"], sel["tau_c"])
        return measures(classification_report([r["gold_label"] for r in rows], pred))

    test_ids = [m["item_id"] for m in manifest if m["split"] == "test"]
    drop = lambda s: [i for i in test_ids if i not in {m["item_id"] for m in s}]  # noqa: E731
    sensitivity = {
        "all_test_pairs": report(test_ids),
        "without_crossing_pairs": report(drop(crossing)),
        "without_pairs_sharing_a_passage_or_claim_with_dev": report(drop(shared)),
        "without_natural_pairs_taken_from_benchmark_b": report(drop(natural)),
        "without_any_of_these": report(drop(crossing + shared + natural)),
    }

    # ---- dev only: would the selection rule choose other values without the crossing dev pairs? ----
    def select(ids):
        rows = [by_id[i] for i in ids]
        logits = np.array([[float(r["logit_entailment"]), float(r["logit_contradiction"]), float(r["logit_neutral"])] for r in rows])
        gold = [r["gold_label"] for r in rows]
        t = fit_temperature(logits, gold)
        op = select_operating_point(sweep(softmax(logits, t), gold))
        return {"n": len(ids), "temperature": round(t, 4), "tau_e": op and op["tau_e"], "tau_c": op and op["tau_c"]}

    dev_ids = [m["item_id"] for m in manifest if m["split"] == "dev"]
    dev_cross = {m["item_id"] for m in crossing if m["split"] == "dev"}
    dev_check = {"frozen_selection": {"temperature": round(sel["temperature"], 4), "tau_e": sel["tau_e"], "tau_c": sel["tau_c"]},
                 "all_dev_pairs": select(dev_ids),
                 "dev_without_crossing_pairs": select([i for i in dev_ids if i not in dev_cross])}

    # ---- Benchmark C lineage ----
    pool = {r["claim_id"]: r for r in read(os.path.join(BENCH, "benchmark_c", "labels", "pool.csv"))}
    decided = {r["claim_id"]: r for r in read(os.path.join(BENCH, "benchmark_c", "labels", "pool_gold.csv"))}
    answers = {}
    with open(os.path.join(BENCH, "benchmark_b", "results", "answers_unguarded.jsonl"), encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            answers[a["qid"]] = a
    lineage = []
    for item in read(os.path.join(BENCH, "benchmark_c", "benchmark_c.csv")):
        passages = " ".join(p["chunk_id"] for p in answers[item["qid"]]["passages"])
        for pos, c in enumerate(json.loads(item["claims"]), 1):
            pr = pool.get(c["claim_id"], {})
            how = (decided[c["claim_id"]]["how"] if c["claim_id"] in decided
                   else "inherited from the Benchmark A label (one passage)" if c["source"] == "Benchmark A pair"
                   else "from the Benchmark B claim labels" if c["source"] == "B answer"
                   else "two students agreed")
            lineage.append({"item_id": item["item_id"], "b_question": item["qid"],
                            "b_question_split": b_questions[item["qid"]]["split"], "condition": item["condition"],
                            "type": item["type"], "twin_of": item["twin_of"], "position": pos,
                            "claim_id": c["claim_id"], "claim_source": c["source"],
                            "source_note": pr.get("source_note", ""), "gold": c["gold"], "label_decided": how,
                            "passages_checked": passages})
    write(os.path.join(OUT, "c_lineage.csv"), lineage)
    # labels really taken over from Benchmark A: a claim from an A pair that the students did not label again for C
    inherited = [r for r in lineage if r["label_decided"].startswith("inherited")]

    summary = {
        "benchmark_a": {
            "pairs": len(pairs), "leaflets_with_one_side_only": len(side),
            "leaflets_on_the_same_side_in_a_and_b": f"{sum(same_side_as_b.values())}/{len(same_side_as_b)}",
            "evidence_from_another_leaflet": sum(m["claim_leaflet"] != m["evidence_leaflet"] for m in manifest),
            "crossing_pairs": [{k: m[k] for k in ("item_id", "split", "claim_leaflet", "evidence_leaflet",
                                                   "evidence_chunk", "evidence_leaflet_split")} for m in crossing],
            "pairs_sharing_a_passage_or_claim_with_the_other_split": [m["item_id"] for m in shared],
            "natural_pairs_from_benchmark_b": [{k: m[k] for k in ("item_id", "split", "from_b_claim", "b_question_split")}
                                               for m in natural],
        },
        "test_sensitivity_frozen_selection": sensitivity,
        "dev_selection_check": dev_check,
        "benchmark_c": {
            "answers": len({r["item_id"] for r in lineage}), "claim_slots": len(lineage),
            "b_questions_used": len({r["b_question"] for r in lineage}),
            "b_question_splits": dict(Counter(r["b_question_split"] for r in lineage)),
            "claim_sources": dict(Counter(r["claim_source"] for r in lineage)),
            "labels_decided": dict(Counter(r["label_decided"] for r in lineage)),
            "inherited_a_labels": len(inherited), "inherited_unique_claims": len({r["claim_id"] for r in inherited}),
            "note": "Benchmark C reuses Benchmark B test questions, their five saved passages, Benchmark B claims and "
                    "Benchmark A pairs. It is a related controlled set, not independent fresh validation.",
        },
    }
    json.dump(summary, open(os.path.join(OUT, "provenance_summary.json"), "w", encoding="utf-8"), indent=2)
    print(json.dumps(summary, indent=1)[:6000])


if __name__ == "__main__":
    main()
