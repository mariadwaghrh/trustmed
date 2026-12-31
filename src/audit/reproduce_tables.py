# D:\Trustmed\src\audit\reproduce_tables.py
"""
Recomputes the numbers of Tables 5.11 to 5.21 from the saved rows, and compares each one with the thesis
(audit item AUD-13: "verify Table 5.11-5.21 from exported rows").

It reads only saved files (scores, labels, answers, timings) and the frozen settings, and it decides every claim
again with its own short code (softmax, max over the passages, the two thresholds), so it does not reuse the code
that first made the tables. Nothing is chosen and no model is run. A mismatch is printed and makes the script exit
with an error.

  python src/audit/reproduce_tables.py
"""
import csv
import json
import math
import os
import statistics
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BENCH = os.path.join(ROOT, "data", "benchmarks")
A, B, C = (os.path.join(BENCH, f"benchmark_{x}") for x in "abc")
OUT = os.path.join(ROOT, "data", "audit")
checks = []


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def softmax(z, t):
    z = np.asarray(z, dtype=float) / t
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)


def check(table, what, thesis, got, tol=0.0015):
    if isinstance(thesis, (int, float)) and isinstance(got, (int, float)):
        ok = abs(thesis - got) <= tol
    else:
        ok = thesis == got
    checks.append({"table": table, "quantity": what, "thesis": thesis, "recomputed": got, "match": "yes" if ok else "NO"})


def decide(e, c, te, tc):
    return "contradicted" if c >= tc else "supported" if e >= te else "insufficient"


def main():
    sel = json.load(open(os.path.join(A, "results", "selection.json"), encoding="utf-8"))
    t, te, tc = sel["temperature"], sel["tau_e"], sel["tau_c"]

    # ---------------- Benchmark A test: Tables 5.11 to 5.15 ----------------
    rows = [r for r in read(os.path.join(A, "results", "scores_cross-encoder-nli-deberta-v3-base.csv")) if r["split"] == "test"]
    split = {r["item_id"]: r for r in read(os.path.join(A, "benchmark_a_split.csv"))}
    for r in rows:
        p = softmax([float(r["logit_entailment"]), float(r["logit_contradiction"]), float(r["logit_neutral"])], t)
        r["pred"] = decide(p[0], p[1], te, tc)
    labels = ["supported", "contradicted", "insufficient"]
    for g, name in zip(labels, ("Supported", "Contradicted", "Insufficiently supported")):
        tp = sum(r["gold_label"] == g and r["pred"] == g for r in rows)
        prec = tp / max(1, sum(r["pred"] == g for r in rows))
        rec = tp / sum(r["gold_label"] == g for r in rows)
        check("5.11", f"{name}: pairs", {"Supported": 43, "Contradicted": 29, "Insufficiently supported": 36}[name],
              sum(r["gold_label"] == g for r in rows))
        check("5.11", f"{name}: precision", {"Supported": 0.745, "Contradicted": 1.0, "Insufficiently supported": 0.698}[name], prec)
        check("5.11", f"{name}: recall", {"Supported": 0.814, "Contradicted": 0.621, "Insufficiently supported": 0.833}[name], rec)
    f1 = []
    for g in labels:
        tp = sum(r["gold_label"] == g and r["pred"] == g for r in rows)
        p_, r_ = tp / max(1, sum(r["pred"] == g for r in rows)), tp / sum(r["gold_label"] == g for r in rows)
        f1.append(2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0)
    check("5.11", "macro-F1", 0.768, float(np.mean(f1)))
    failing = [r for r in rows if r["gold_label"] != "supported"]
    fa = sum(r["pred"] == "supported" for r in failing)
    good = [r for r in rows if r["gold_label"] == "supported"]
    fr = sum(r["pred"] != "supported" for r in good)
    cr = sum(r["pred"] == "contradicted" for r in rows if r["gold_label"] == "contradicted")
    acc = sum(r["pred"] == r["gold_label"] for r in rows)
    check("5.12", "false accepts (of 65)", 12, fa)
    check("5.12", "false-accept 95% interval", (0.109, 0.296), wilson(fa, len(failing)))
    check("5.12", "contradiction recall (of 29)", 18, cr)
    check("5.12", "false rejects (of 43)", 8, fr)
    check("5.12", "accuracy (of 108)", 83, acc)
    conf = {g: Counter(r["pred"] for r in rows if r["gold_label"] == g) for g in labels}
    check("5.13", "confusion matrix rows S, C, I", [[35, 0, 8], [6, 18, 5], [6, 0, 30]],
          [[conf[g][p] for p in labels] for g in labels])
    kinds = {"negation_flip": (9, 8, 0), "numerical_alteration": (8, 4, 1), "contraindication_inversion": (4, 4, 0),
             "interaction_swap": (3, 2, 0)}
    contra = [r for r in rows if r["gold_label"] == "contradicted"]
    for k, exp in kinds.items():
        sub = [r for r in contra if r["construction"] == k]
        check("5.14", k, exp, (len(sub), sum(r["pred"] == "contradicted" for r in sub), sum(r["pred"] == "supported" for r in sub)))
    nat = [r for r in contra if r["construction"].startswith("natural")]
    check("5.14", "natural errors", (3, 0, 3), (len(nat), sum(r["pred"] == "contradicted" for r in nat), sum(r["pred"] == "supported" for r in nat)))
    flipped = [r for r in contra if split[r["item_id"]]["intended_label"] == "supported"]
    check("5.14", "built as supported, judged contradicted", (2, 0, 2),
          (len(flipped), sum(r["pred"] == "contradicted" for r in flipped), sum(r["pred"] == "supported" for r in flipped)))
    cats = {"dosage_administration": ((3, 13), (2, 5), (1, 12)), "contraindications_pregnancy": ((3, 14), (6, 9), (2, 11)),
            "interactions": ((2, 15), (5, 7), (2, 9)), "adverse_effects_overdose": ((2, 8), (1, 3), (1, 4)),
            "storage_excipients": ((2, 15), (4, 5), (2, 7))}
    for cat, exp in cats.items():
        s = [r for r in rows if r["category"] == cat]
        f = [r for r in s if r["gold_label"] != "supported"]
        cc = [r for r in s if r["gold_label"] == "contradicted"]
        gg = [r for r in s if r["gold_label"] == "supported"]
        check("5.15", cat, exp, ((sum(r["pred"] == "supported" for r in f), len(f)),
                                 (sum(r["pred"] == "contradicted" for r in cc), len(cc)),
                                 (sum(r["pred"] != "supported" for r in gg), len(gg))))

    # ---------------- Benchmark B: Tables 5.16, 5.19, 5.20, 5.21 ----------------
    scores = jsonl(os.path.join(B, "results", "guard_scores.jsonl"))

    def es(entry, agg="max", unit="passage", temp=t, raw=False):
        if agg == "concat":
            p = softmax(entry["concat"], temp)
            return p[0], p[1]
        per = entry["raw"] if raw else entry["passage"]
        n = {"max": len(per), "top1": 1, "top2": 2}[agg]
        p = np.vstack([softmax(s, temp) for s in entry["sentence"][:n]]) if unit == "sentence" else softmax(per[:n], temp)
        return p[:, 0].max(), p[:, 1].max()

    def answer_gold(r):
        kept = [c["gold"] for c in r["claims"] if c["gold"] not in ("D", "X")]
        if not kept:
            return "declined"
        return "supported" if all(g == "S" for g in kept) else "failing"

    test = [r for r in scores if r["split"] == "test"]
    rel = {"unguarded": lambda r: True,
           "whole": lambda r: decide(*es(r["whole"]), te, tc) == "supported",
           "claim": lambda r: bool(r["claims"]) and all(decide(*es(c), te, tc) == "supported" for c in r["claims"])}
    exp = {"unguarded": (40, 2, 0, 26, 12), "whole": (22, 2, 6, 20, 0), "claim": (18, 0, 8, 18, 0)}
    for cfg, f in rel.items():
        gold = [(answer_gold(r), f(r)) for r in test]
        check("5.16", f"{cfg}: released, failing released, supported withheld, supported released, declined released",
              exp[cfg], (sum(x for _, x in gold), sum(g == "failing" and x for g, x in gold),
                         sum(g == "supported" and not x for g, x in gold), sum(g == "supported" and x for g, x in gold),
                         sum(g == "declined" and x for g, x in gold)))
    dev_claims = [c for r in scores if r["split"] == "dev" for c in r["claims"] if c["gold"] in ("S", "C", "I")]
    variants = {"max (chosen)": ({}, (1, 23)), "first passage only": ({"agg": "top1"}, (0, 36)),
                "first two passages": ({"agg": "top2"}, (1, 23)), "all passages joined": ({"agg": "concat"}, (1, 27)),
                "single sentences": ({"unit": "sentence"}, (0, 62)), "without the list rewriting": ({"raw": True}, (1, 23)),
                "T = 1": ({"temp": 1.0}, (0, 64))}
    for name, (kw, e) in variants.items():
        pred = [(c["gold"], decide(*es(c, **kw), te, tc)) for c in dev_claims]
        check("5.19", f"{name}: false accepts of 2, false rejects of 85", e,
              (sum(g != "S" and p == "supported" for g, p in pred), sum(g == "S" and p != "supported" for g, p in pred)))
    labels_b = read(os.path.join(B, "labels", "claim_labels.csv"))
    gold_b = read(os.path.join(B, "labels", "claim_gold.csv"))
    check("5.20", "claims in 100 answers", 186, len(gold_b))
    check("5.20", "answers", 100, len({r["qid"] for r in gold_b}))
    bad_answers = {r["qid"] for r in gold_b if r["split_ok"].lower() == "n"}
    check("5.20", "answers split correctly", 99, 100 - len(bad_answers))
    both = [(r["split_ok_1"].lower(), r["split_ok_2"].lower()) for r in labels_b]
    check("5.20", "students agree on the split", 177, sum(a == b for a, b in both))
    answers = jsonl(os.path.join(B, "results", "answers_unguarded.jsonl"))

    def p95(v):
        v = sorted(v)
        return v[max(0, math.ceil(0.95 * len(v)) - 1)]

    # Table 5.21 (revised 31/12/2026, AUD-12): the end-to-end run on the laptop, 24 non-benchmark questions; the
    # medians and 95th percentiles are over the 23 questions after the first, and the first (cold) is given apart
    timing = read(os.path.join(BENCH, "end_to_end_timing.csv"))
    warm = [r for r in timing if r["cold"] == "False"]
    total = sum(float(r["total_sec"]) for r in warm)
    for key, (med, hi, share, tol) in {"retrieval_sec": (0.11, 0.14, 0.2, 0.006), "generation_sec": (50.5, 61.0, 89.8, 0.051),
                                       "guardrail_sec": (3.8, 10.3, 10.0, 0.051), "total_sec": (55.2, 69.0, 100.0, 0.051)}.items():
        v = [float(r[key]) for r in warm]
        check("5.21", f"{key} median", med, statistics.median(v), tol=tol)
        check("5.21", f"{key} 95th percentile", hi, p95(v), tol=tol)
        check("5.21", f"{key} share of the total (%)", share, 100 * sum(v) / total, tol=0.051)
    check("5.21", "first question (cold), total", 76.8, float([r for r in timing if r["cold"] == "True"][0]["total_sec"]),
          tol=0.051)

    # Section 5.10 text: the generation times of the 100 Benchmark B answers and the system check of the guardrail
    check("5.10", "B: median time to generate an answer (s)", 48.4, statistics.median(a["total_sec"] for a in answers), tol=0.051)
    check("5.10", "B: median time reading the passages (s)", 42.4, statistics.median(a["reading_sec"] for a in answers), tol=0.051)
    check("5.10", "B: median writing speed (tokens/s)", 5.9,
          statistics.median(a["writing_speed_tok_per_sec"] for a in answers), tol=0.051)
    check("5.10", "B: searches slower than 5 s", 13, sum(a["retrieval_sec"] > 5 for a in answers))
    sc = json.load(open(os.path.join(B, "results", "guard_test.json"), encoding="utf-8"))["system_check"]
    check("5.10", "B test: claim-level guardrail median of the running system (s)", 3.8,
          sc.get("median_sec", sc.get("median")), tol=0.051)

    # ---------------- Table 5.17: citations ----------------
    from openpyxl import load_workbook
    send = os.path.join(B, "labels", "citations", "to_send")

    def sheet(name):
        ws = load_workbook(os.path.join(send, f"{name}.xlsx"))["Citations"]
        return {r[0]: [str(v or "").strip().lower() for v in r[5:8]] for r in ws.iter_rows(min_row=2, values_only=True) if r[0]}

    h, l, m = sheet("citations_hala"), sheet("citations_leen"), sheet("decide_maria")
    for i, (name, exp_k) in enumerate((("right leaflet", 24), ("right section", 22), ("passage supports the claim", 18))):
        final = [h[k][i] if h[k][i] == l[k][i] else m[k][i] for k in h]
        k = sum(v == "y" for v in final)
        check("5.17", f"{name} (of 24)", exp_k, k)
        check("5.17", f"{name} 95% interval", {24: (0.862, 1.0), 22: (0.742, 0.977), 18: (0.551, 0.88)}[exp_k], wilson(k, len(final)))

    # ---------------- Table 5.18: Benchmark C ----------------
    citems = jsonl(os.path.join(C, "results", "scores.jsonl"))
    for typ, e in {"one_C": (8, 2, 6), "one_I": (6, 4, 5), "two_same": (4, 1, 2), "mixed": (4, 3, 4)}.items():
        s = [x for x in citems if x["type"] == typ]
        check("5.18", typ, e, (len(s), sum(x["whole_withheld"] for x in s), sum(x["claim_withheld"] for x in s)))
    f = [x for x in citems if x["condition"] == "failing"]
    g = [x for x in citems if x["condition"] == "supported"]
    check("5.18", "all failing answers", (22, 10, 17), (len(f), sum(x["whole_withheld"] for x in f), sum(x["claim_withheld"] for x in f)))
    check("5.18", "supported answers withheld", (25, 5, 11), (len(g), sum(x["whole_withheld"] for x in g), sum(x["claim_withheld"] for x in g)))
    # the claim-level decision of Benchmark C, decided again from its saved logits
    redo = []
    for x in citems:
        st = [decide(*(lambda p: (p[:, 0].max(), p[:, 1].max()))(softmax(cl["passage"], t)), te, tc) for cl in x["claims"]]
        redo.append(any(s != "supported" for s in st) == x["claim_withheld"])
    check("5.18", "claim-level decisions decided again from the logits", len(citems), sum(redo))

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "reproduce_tables.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(checks[0]))
        w.writeheader()
        for c in checks:
            w.writerow({**c, "recomputed": json.dumps(c["recomputed"]) if not isinstance(c["recomputed"], (int, float)) else
                        round(c["recomputed"], 4)})
    bad = [c for c in checks if c["match"] != "yes"]
    for c in checks:
        print(f"{c['match']:3} {c['table']:5} {c['quantity'][:70]:70} thesis {c['thesis']}  recomputed {c['recomputed'] if not isinstance(c['recomputed'], float) else round(c['recomputed'], 4)}")
    print(f"\n{len(checks) - len(bad)} of {len(checks)} numbers match.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
