# D:\Trustmed\src\benchmark_a\split.py
"""
Step 5 — splitting Benchmark A: development about 60% / test about 40% + 5 folds inside development (Section 3.12).

The split is not chosen here. Every medicine goes to the side it has in Benchmark B (benchmark_b/questions.csv):
the 40 natural errors of Benchmark A are claims from the answers to Benchmark B questions, so a medicine that is
"dev" in one benchmark and "test" in the other would let test answers be seen while the settings are chosen.
(Decided on 2026-12-17, before any pair was scored. Before that, this script searched for its own random split.)

Preventing leakage:
  - The split is by leaflet: all items of one medicine are on the same side (document-level held-out).
  - So every original claim is on the same side as its perturbations, because they come from the same leaflet.
    (The script also checks this directly on group_id.)
  - A natural error follows the medicine its question asks about: its group_id is the question id (B001, ...).
  - An entity_mismatch pair follows the leaflet of its claim. Its passage comes from another leaflet, which can be
    on the other side; the script counts these passages.

The test part is used only once, for the final results. Every choice of checkpoint, aggregation,
calibration and thresholds is made on dev with 5-fold CV.

Usage:
  python src/benchmark_a/split.py
"""
import argparse
import os
from collections import Counter, defaultdict

from sklearn.model_selection import StratifiedGroupKFold

from common import BENCH_DIR, LABELS, QUOTAS, SEED, bench_dir_arg, read_csv, write_csv

B_QUESTIONS = os.path.join(os.path.dirname(BENCH_DIR), "benchmark_b", "questions.csv")
N_FOLDS = 5


def benchmark_b_split():
    """({medicine: dev or test}, {question id: medicine}) from Benchmark B."""
    side, asked = {}, {}
    for q in read_csv(B_QUESTIONS):
        if side.setdefault(q["medicine"], q["split"]) != q["split"]:
            raise SystemExit(f"⛔ {q['medicine']} is on both sides of Benchmark B. Run build_benchmark_b.py again.")
        asked[q["qid"]] = q["medicine"]
    return side, asked


def main():
    parser = bench_dir_arg(argparse.ArgumentParser(description=__doc__,
                                                   formatter_class=argparse.RawDescriptionHelpFormatter))
    args = parser.parse_args()
    rows = read_csv(os.path.join(args.dir, "benchmark_a_final.csv"))
    side, asked = benchmark_b_split()

    # entity_mismatch: the evidence is about another medicine, but the group must stay with the leaflet of the original claim
    origin_med = {}
    for r in rows:
        if r["construction"] != "entity_mismatch":
            origin_med.setdefault(r["group_id"], r["medicine"])
    for r in rows:
        r["split_medicine"] = asked.get(r["group_id"]) or origin_med.get(r["group_id"], r["medicine"])

    cells_by_med = defaultdict(Counter)
    totals = Counter()
    for r in rows:
        cell = (r["gold_label"], r["category"])
        cells_by_med[r["split_medicine"]][cell] += 1
        totals[cell] += 1

    unknown = sorted(set(cells_by_med) - set(side))
    if unknown:
        raise SystemExit(f"⛔ no Benchmark B question is about {', '.join(unknown)}, so the side is not known")
    for r in rows:
        r["split"] = side[r["split_medicine"]]
        r["fold"] = ""
    test_meds = {m for m in cells_by_med if side[m] == "test"}

    # Leakage check: no group on both sides
    sides = defaultdict(set)
    for r in rows:
        sides[r["group_id"]].add(r["split"])
    leaked = [g for g, s in sides.items() if len(s) > 1]
    assert not leaked, f"Leakage! Groups on both sides: {leaked[:5]}"

    # 5 folds inside dev: stratified by label, groups = leaflet
    dev = [r for r in rows if r["split"] == "dev"]
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, idx) in enumerate(sgkf.split(dev, [r["gold_label"] for r in dev],
                                               [r["split_medicine"] for r in dev])):
        for i in idx:
            dev[i]["fold"] = str(fold)

    fields = ["item_id", "split", "fold", "group_id", "gold_label", "intended_label", "construction",
              "category", "medicine", "split_medicine", "chunk_id", "section", "page", "evidence", "claim"]
    out = os.path.join(args.dir, "benchmark_a_split.csv")
    write_csv(out, sorted(rows, key=lambda r: r["item_id"]), fields)

    # Report
    n_test = sum(r["split"] == "test" for r in rows)
    print(f"📄 {out}\n   dev={len(rows) - n_test}  test={n_test}  ({n_test / len(rows):.1%} test)")
    print(f"   test leaflets ({len(test_meds)}): {', '.join(sorted(test_meds))}")
    crossed = Counter(r["split"] for r in rows if side.get(r["medicine"], r["split"]) != r["split"])
    print(f"   passages from a leaflet of the other side: {crossed['dev']} in dev, {crossed['test']} in test\n")
    print(f"   {'category':30}" + "".join(f"{l[:5]:>12}" for l in LABELS) + "   (test share in each cell)")
    for cat in QUOTAS:
        line = ""
        for lab in LABELS:
            tot = totals[(lab, cat)]
            t = sum(cells_by_med[m][(lab, cat)] for m in test_meds)
            line += f"{(f'{t}/{tot}' if tot else '-'):>12}"
        print(f"   {cat:30}{line}")
    print("\n   folds (dev):")
    for f in range(N_FOLDS):
        fr = [r for r in dev if r["fold"] == str(f)]
        print(f"     fold {f}: n={len(fr):3}  leaflets={len({r['split_medicine'] for r in fr})}  "
              f"{dict(Counter(r['gold_label'] for r in fr))}")


if __name__ == "__main__":
    main()
