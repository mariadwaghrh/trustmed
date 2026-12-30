# D:\Trustmed\src\benchmark_c\score_benchmark_c.py
"""
Benchmark C (Section 5.8, RQ4): claim-level against whole-answer checking on the 47 built answers.

  python src/benchmark_c/score_benchmark_c.py         # once; refuses to run again without --rerun-reason

Both methods use the same model, temperature, thresholds, aggregation and evidence unit (chosen on development data:
benchmark_a/results/selection.json and benchmark_b/results/guard_choice.json) and the same passages, the five the
system read for the item's question. Claim-level withholds an answer if any stored claim is not Supported;
whole-answer checks the stored claims joined into one hypothesis. "Detected" = the answer is withheld.
The largest number of tokens of any pair is saved, to show that nothing was cut at 512 (Section 5.8).
"""
import argparse
import csv
import datetime
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
sys.path[:0] = [os.path.join(SRC, "benchmark_b")]

import guard_benchmark_b as gb  # noqa: E402  (also sets the paths and the console encoding)

C_DIR = os.path.join(ROOT, "data", "benchmarks", "benchmark_c")
ITEMS = os.path.join(C_DIR, "benchmark_c.csv")
OUT = os.path.join(C_DIR, "results")
SCORES = os.path.join(OUT, "scores.jsonl")
RESULT = os.path.join(OUT, "result.json")
TYPES = ["one_C", "one_I", "two_same", "mixed"]


def score_items(sc):
    """Every item with the scored variants of each stored claim and of the joined claims."""
    passages = {a["qid"]: a["passages"] for a in gb.answers()}
    out = []
    for it in csv.DictReader(open(ITEMS, encoding="utf-8-sig")):
        claims = json.loads(it["claims"])
        ps = passages[it["qid"]]
        hyps = [sc.g.decomposer.to_hypothesis(c["claim"]) for c in claims]
        out.append((it, claims, [sc.all_units(h, ps) for h in hyps], sc.all_units(" ".join(hyps), ps)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rerun-reason", default=None)
    ap.add_argument("--source", default="model", help="'model' (run it here) or the path of gpu_job_scores.csv")
    args = ap.parse_args()
    if os.path.exists(RESULT) and not args.rerun_reason:
        raise SystemExit(f"⛔ {RESULT} exists: Benchmark C is judged once. A real reason (a bug) goes in --rerun-reason.")
    sel = gb.selection()
    ch = json.load(open(gb.CHOICE, encoding="utf-8"))
    agg, unit, t, te, tc = ch["aggregation"], ch["unit"], sel["temperature"], sel["tau_e"], sel["tau_c"]

    sc = gb.Scorer(sel["model"], args.source)
    os.makedirs(OUT, exist_ok=True)
    rows = []
    with open(SCORES, "w", encoding="utf-8") as f:
        for it, claims, per, whole in score_items(sc):
            claim_status = [gb.status(*gb.scores_of(u, agg, unit, t), te, tc) for u in per]
            whole_status = gb.status(*gb.scores_of(whole, agg, unit, t), te, tc)
            row = {"item_id": it["item_id"], "qid": it["qid"], "condition": it["condition"], "type": it["type"],
                   "n_claims": len(claims), "gold": [c["gold"] for c in claims], "claim_status": claim_status,
                   "whole_status": whole_status,
                   "claim_withheld": any(s != "supported" for s in claim_status),
                   "whole_withheld": whole_status != "supported",
                   "max_tokens": max([u["max_tokens"] for u in per] + [whole["max_tokens"]]),
                   "claims": per, "whole": whole}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
            print(f"  {it['item_id']} {it['type']:9} claim {'withheld' if row['claim_withheld'] else 'released'}"
                  f" | whole {'withheld' if row['whole_withheld'] else 'released'}")

    table = defaultdict(lambda: {"answers": 0, "whole": 0, "claim": 0})
    for r in rows:
        key = r["type"] if r["condition"] == "failing" else "supported"
        for k in (key, "all_failing" if r["condition"] == "failing" else None):
            if k:
                table[k]["answers"] += 1
                table[k]["whole"] += r["whole_withheld"]
                table[k]["claim"] += r["claim_withheld"]
    one = [r for r in rows if r["type"] in ("one_C", "one_I")]
    disagree = [r for r in rows if r["claim_withheld"] != r["whole_withheld"]]
    result = {
        "made": datetime.datetime.now().isoformat(timespec="seconds"), "rerun_reason": args.rerun_reason,
        "settings": {**ch["from_selection"], "aggregation": agg, "unit": unit},
        "n_items": len(rows), "table": dict(table),
        "one_failing_claim": {"answers": len(one), "whole": sum(r["whole_withheld"] for r in one),
                              "claim": sum(r["claim_withheld"] for r in one)},
        "disagreements": [{"item_id": r["item_id"], "type": r["type"], "claim_withheld": r["claim_withheld"],
                           "whole_withheld": r["whole_withheld"],
                           "right": "claim" if r["claim_withheld"] == (r["condition"] == "failing") else "whole"}
                          for r in disagree],
        "max_pair_tokens": max(r["max_tokens"] for r in rows),
        "by_length": {n: {"answers": sum(r["n_claims"] == n for r in rows),
                          "supported_withheld_claim": sum(r["n_claims"] == n and r["condition"] == "supported"
                                                          and r["claim_withheld"] for r in rows)}
                      for n in sorted({r["n_claims"] for r in rows})},
    }
    json.dump(result, open(RESULT, "w", encoding="utf-8"), indent=2)
    print(f"\n📄 {RESULT}")
    for k in TYPES + ["all_failing", "supported"]:
        v = table.get(k)
        if v:
            print(f"   {k:12} n={v['answers']:2}  whole withheld {v['whole']:2}  claim withheld {v['claim']:2}")
    print(f"   methods disagree on {len(disagree)} answers; largest pair {result['max_pair_tokens']} tokens")


if __name__ == "__main__":
    main()
