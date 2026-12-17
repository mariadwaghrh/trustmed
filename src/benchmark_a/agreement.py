# D:\Trustmed\src\benchmark_a\agreement.py
"""
Step 4 — agreement between annotators, settling disagreements, and the final benchmark (Section 3.5.4).

Run it more than once; each time it continues from where you stopped:
  1) after everyone finishes round1: computes Cohen's kappa and writes disagreement_log.csv.
     The two annotators who disagree discuss the item and write resolved_label (if they agree). The disagreement stays on record.
  2) items still not settled go to adjudication_<name>.csv for the third student (who has not seen the two labels).
  3) when everything is settled: benchmark_a_final.csv + benchmark_a_excluded.csv.

The condition (§3.5.4): kappa ≥ 0.70 before the benchmark is used. If it is lower, no final file is made:
revise the guideline and label the affected part again.

Also: kappa of the same student between round1 and round2, for dosage and contraindications (intra-annotator).

Usage:
  python src/benchmark_a/agreement.py
"""
import argparse
import os
from collections import Counter, defaultdict

from sklearn.metrics import cohen_kappa_score

from common import (ANNOTATORS, EXCLUDE, bench_dir_arg, normalize_label,
                    read_csv, write_csv)

KAPPA_MIN = 0.70
LOG_FIELDS = ["item_id", "category", "construction", "annotator_1", "label_1", "note_1",
              "annotator_2", "label_2", "note_2", "resolved_label", "resolution_note"]
ADJ_FIELDS = ["item_id", "evidence", "claim", "label", "note"]
FINAL_FIELDS = ["item_id", "group_id", "gold_label", "label_source", "intended_label", "construction",
                "category", "medicine", "chunk_id", "section", "page", "evidence", "claim"]


def _read_labels(path):
    """{item_id: (label, note)}; stops if a value is not understood."""
    if not os.path.exists(path):
        return None
    out, bad = {}, []
    for r in read_csv(path):
        raw = r.get("label", "")
        lab = normalize_label(raw)
        if raw.strip() and lab is None:
            bad.append(f"{r['item_id']}='{raw}'")
        out[r["item_id"]] = (lab, r.get("note", "").strip())
    if bad:
        raise SystemExit(f"⛔ {os.path.basename(path)}: values not understood {bad[:8]}. Use S / C / I / X")
    return out


def _kappa(a, b):
    if not a:
        return float("nan")
    if len(set(a) | set(b)) == 1:
        return 1.0
    return cohen_kappa_score(a, b)


def main():
    parser = bench_dir_arg(argparse.ArgumentParser(description=__doc__,
                                                   formatter_class=argparse.RawDescriptionHelpFormatter))
    args = parser.parse_args()
    ann_dir = os.path.join(args.dir, "annotation")
    key = {k["item_id"]: k for k in read_csv(os.path.join(ann_dir, "items_key.csv"))}

    r1 = {n: _read_labels(os.path.join(ann_dir, f"sheet_{n}_round1.csv")) for n in ANNOTATORS}
    missing = []
    for item_id, k in key.items():
        for a in (k["annotator_1"], k["annotator_2"]):
            if not r1[a] or not r1[a].get(item_id, (None,))[0]:
                missing.append((a, item_id))
    if missing:
        per = Counter(a for a, _ in missing)
        print("⏳ round1 is not finished: " + ", ".join(f"{a}, left: {n}" for a, n in per.items()))
        return

    # ---------- inter-annotator ----------
    print("=" * 64 + "\nInter-annotator agreement (Cohen's kappa), round1\n" + "=" * 64)
    pooled_a, pooled_b, disagreements = [], [], []
    per_pair = defaultdict(lambda: ([], []))
    n_excl_flag = 0
    for item_id, k in key.items():
        a1, a2 = k["annotator_1"], k["annotator_2"]
        (l1, n1), (l2, n2) = r1[a1][item_id], r1[a2][item_id]
        if EXCLUDE in (l1, l2):
            n_excl_flag += 1
        pooled_a.append(l1); pooled_b.append(l2)
        per_pair[(a1, a2)][0].append(l1); per_pair[(a1, a2)][1].append(l2)
        if l1 != l2:
            disagreements.append({"item_id": item_id, "category": k["category"],
                                  "construction": k["construction"], "annotator_1": a1, "label_1": l1,
                                  "note_1": n1, "annotator_2": a2, "label_2": l2, "note_2": n2})
    for (a1, a2), (x, y) in per_pair.items():
        agree = sum(p == q for p, q in zip(x, y)) / len(x)
        print(f"  {a1:6} × {a2:6}  n={len(x):3}  agreement={agree:.1%}  kappa={_kappa(x, y):.3f}")
    kappa = _kappa(pooled_a, pooled_b)
    obs = sum(p == q for p, q in zip(pooled_a, pooled_b)) / len(pooled_a)
    status = "✅ PASS" if kappa >= KAPPA_MIN else "❌ FAIL"
    print(f"  {'pooled':15}  n={len(pooled_a):3}  agreement={obs:.1%}  kappa={kappa:.3f}   {status} (≥ {KAPPA_MIN})")
    print(f"  items marked X (exclude) by at least one student: {n_excl_flag}")

    by_cat = defaultdict(lambda: [0, 0])
    for d in disagreements:
        by_cat[d["category"]][0] += 1
    for k in key.values():
        by_cat[k["category"]][1] += 1
    print("  disagreements by category: " + ", ".join(f"{c}={a}/{t}" for c, (a, t) in by_cat.items()))

    # ---------- intra-annotator ----------
    print("\nIntra-annotator agreement (round1 vs round2: dosage + contraindications)")
    for n in ANNOTATORS:
        r2 = _read_labels(os.path.join(ann_dir, f"sheet_{n}_round2.csv"))
        if not r2:
            print(f"  {n:6}  no round2 sheet"); continue
        ids = [i for i, (lab, _) in r2.items() if lab]
        if len(ids) < len(r2):
            print(f"  {n:6}  ⏳ round2, left: {len(r2) - len(ids)}"); continue
        x = [r1[n][i][0] for i in ids]; y = [r2[i][0] for i in ids]
        print(f"  {n:6}  n={len(ids):3}  kappa={_kappa(x, y):.3f}")

    # ---------- disagreement log (keeps what was already written) ----------
    log_path = os.path.join(ann_dir, "disagreement_log.csv")
    old = {r["item_id"]: r for r in read_csv(log_path)} if os.path.exists(log_path) else {}
    for d in disagreements:
        prev = old.get(d["item_id"], {})
        d["resolved_label"] = prev.get("resolved_label", "")
        d["resolution_note"] = prev.get("resolution_note", "")
    write_csv(log_path, disagreements, LOG_FIELDS)
    print(f"\n📝 {log_path}: {len(disagreements)} disagreements")

    if kappa < KAPPA_MIN:
        print("\n❌ kappa is below 0.70: revise the annotation guideline and label the affected part again "
              "(see the disagreements by category above). No final file was made.")
        return

    # ---------- discussion, then the adjudicator ----------
    gold = {}
    for item_id, k in key.items():
        l1, l2 = r1[k["annotator_1"]][item_id][0], r1[k["annotator_2"]][item_id][0]
        if l1 == l2:
            gold[item_id] = (l1, "agreed")
    unresolved = []
    for d in disagreements:
        res = normalize_label(d["resolved_label"])
        if res:
            gold[d["item_id"]] = (res, "discussion")
        else:
            unresolved.append(d["item_id"])

    if unresolved:
        by_adj = defaultdict(list)
        for i in unresolved:
            by_adj[key[i]["adjudicator"]].append(i)
        pending = 0
        for adj, ids in by_adj.items():
            path = os.path.join(ann_dir, f"adjudication_{adj}.csv")
            existing = _read_labels(path) or {}
            rows = [{"item_id": i, "evidence": key[i]["evidence"], "claim": key[i]["claim"],
                     "label": existing.get(i, ("", ""))[0] or "", "note": existing.get(i, ("", ""))[1]}
                    for i in ids]
            write_csv(path, rows, ADJ_FIELDS)
            for i in ids:
                lab = existing.get(i, (None,))[0]
                if lab:
                    gold[i] = (lab, "adjudicated")
                else:
                    pending += 1
        if pending:
            print(f"⏳ {pending} items still need a decision: fill resolved_label in the log after discussing, "
                  f"and what is not settled goes to adjudication_<name>.csv")
            return

    final = [dict(key[i], gold_label=lab, label_source=src) for i, (lab, src) in sorted(gold.items())
             if lab != EXCLUDE]
    excluded = [dict(key[i], gold_label=lab, label_source=src) for i, (lab, src) in sorted(gold.items())
                if lab == EXCLUDE]
    write_csv(os.path.join(args.dir, "benchmark_a_final.csv"), final, FINAL_FIELDS)
    write_csv(os.path.join(args.dir, "benchmark_a_excluded.csv"), excluded, FINAL_FIELDS)

    print(f"\n✅ benchmark_a_final.csv: {len(final)} item | excluded: {len(excluded)} "
          f"({len(excluded) / len(key):.1%}) | source: {dict(Counter(s for _, s in gold.values()))}")
    print("   gold against intended (for example, how many perturbations really came out contradicted):")
    conf = Counter((r["intended_label"], r["gold_label"]) for r in final)
    labs = ["supported", "contradicted", "insufficient"]
    corner = "intended / gold"
    print(f"   {corner:16}" + "".join(f"{l:>14}" for l in labs))
    for a in labs:
        print(f"   {a:16}" + "".join(f"{conf[(a, b)]:>14}" for b in labs))
    print("   counts: " + str(dict(Counter(r["gold_label"] for r in final))) + " (100 of each required)")


if __name__ == "__main__":
    main()
