# D:\Trustmed\src\audit\agreement_tables.py
"""
Agreement between the students, in full (audit item AUD-08).

For every labelled set it writes the contingency table of the two first labels, the percentage agreement,
Cohen's kappa, kappa for each pairing of students (the pairings rotate), the positive specific agreement of each
label (2a / (2a + b + c), useful for rare labels), and how the disagreements were decided.
Sets: Benchmark A round 1 (260 pairs), Benchmark B claims (186), the natural set claims (107), the Benchmark C
claims that needed labels (121), the citation check (24 claims, 3 questions each) and the claim-splitting check
of Benchmark B (split_ok). Read-only; outputs in data/audit/agreement/.

  python src/audit/agreement_tables.py
"""
import csv
import json
import os
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BENCH = os.path.join(ROOT, "data", "benchmarks")
OUT = os.path.join(ROOT, "data", "audit", "agreement")


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def kappa(x, y):
    n = len(x)
    if not n:
        return None
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[k] * cy[k] for k in set(x) | set(y)) / n ** 2
    return 1.0 if pe == 1 else round((po - pe) / (1 - pe), 3)


def table(x, y, labels):
    m = {a: {b: 0 for b in labels} for a in labels}
    for a, b in zip(x, y):
        m[a][b] += 1
    return m


def positive_agreement(x, y, labels):
    out = {}
    for lab in labels:
        both = sum(a == lab and b == lab for a, b in zip(x, y))
        one = sum((a == lab) != (b == lab) for a, b in zip(x, y))
        out[lab] = {"both": both, "only_one": one,
                    "agreement": round(2 * both / (2 * both + one), 3) if both + one else None}
    return out


def summarise(name, rows, labels, note=""):
    """rows: dicts with a1, a2 (students), l1, l2 (labels), how (how the final label was set)."""
    x, y = [r["l1"] for r in rows], [r["l2"] for r in rows]
    by_pair = defaultdict(list)
    for r in rows:
        by_pair[" x ".join(sorted((r["a1"], r["a2"])))].append(r)
    out = {
        "set": name, "n": len(rows), "note": note,
        "agreement": f"{sum(a == b for a, b in zip(x, y))}/{len(rows)}",
        "agreement_pct": round(100 * sum(a == b for a, b in zip(x, y)) / len(rows), 1),
        "kappa": kappa(x, y),
        "first_label_counts": {"student_1": dict(Counter(x)), "student_2": dict(Counter(y))},
        "contingency_rows_student_1_cols_student_2": table(x, y, labels),
        "positive_specific_agreement": positive_agreement(x, y, labels),
        "by_pairing": {p: {"n": len(v), "agreement": f"{sum(r['l1'] == r['l2'] for r in v)}/{len(v)}",
                           "kappa": kappa([r["l1"] for r in v], [r["l2"] for r in v])} for p, v in sorted(by_pair.items())},
        "disagreements_decided": dict(Counter(r["how"] for r in rows if r["l1"] != r["l2"])),
    }
    return out


def a_round1():
    key = {r["item_id"]: r for r in read(os.path.join(BENCH, "benchmark_a", "annotation", "items_key.csv"))}
    sheets = {}
    for name in ("maria", "hala", "leen"):
        for r in read(os.path.join(BENCH, "benchmark_a", "annotation", f"sheet_{name}_round1.csv")):
            sheets[(name, r["item_id"])] = r["label"].strip().upper()[:1]
    log = {r["item_id"]: r for r in read(os.path.join(BENCH, "benchmark_a", "annotation", "disagreement_log.csv"))}
    rows = []
    for i, k in key.items():
        l1, l2 = sheets.get((k["annotator_1"], i)), sheets.get((k["annotator_2"], i))
        if not l1 or not l2:
            continue
        # the log keeps the agreed label of each disagreement, not who settled it; Section 5.3 states that all 23
        # were settled by discussion between the two students who had disagreed
        how = "settled, agreed label in disagreement_log.csv" if l1 != l2 else "agreed"
        rows.append({"id": i, "a1": k["annotator_1"], "a2": k["annotator_2"], "l1": l1, "l2": l2, "how": how,
                     "final": log.get(i, {}).get("resolved_label", "")})
    s = summarise("Benchmark A, round 1", rows, ["S", "C", "I", "X"],
                  "X = 'exclude' in the sheets: the student finds that the passage alone cannot settle the claim, "
                  "for example because the passage is cut off (Section 3.5.4). It is a fourth label in kappa, not a "
                  "missing value, so a pair with X and I counts as a disagreement. The log keeps the agreed label of "
                  "every disagreement but not who settled it; Section 5.3 states that the two students settled all "
                  "23 by discussion. No pair was excluded.")
    s["x_disagreements"] = [{"item_id": r["id"], "labels": f"{r['l1']} / {r['l2']}", "decided": r["final"]}
                            for r in rows if "X" in (r["l1"], r["l2"]) and r["l1"] != r["l2"]]
    excluded = read(os.path.join(BENCH, "benchmark_a", "benchmark_a_excluded.csv"))
    s["excluded_items"] = len(excluded)
    return s


def b_claims(path, name, note=""):
    gold_path = os.path.join(os.path.dirname(path), "claim_gold.csv")
    gold = {r["claim_id"]: r for r in read(gold_path)} if os.path.exists(gold_path) else {}
    rows = []
    for r in read(path):
        if not r["label_1"] or not r["label_2"]:
            continue
        g = gold.get(r["claim_id"], {})
        rows.append({"id": r["claim_id"], "a1": r["annotator_1"], "a2": r["annotator_2"], "l1": r["label_1"].upper(),
                     "l2": r["label_2"].upper(), "how": g.get("how", "") or "agreed"})
    s = summarise(name, rows, ["S", "C", "I", "D", "X"], note)
    if rows and "split_ok_1" in read(path)[0]:
        sp = [(r["split_ok_1"].lower(), r["split_ok_2"].lower()) for r in read(path) if r["split_ok_1"] and r["split_ok_2"]]
        s["claim_splitting_check"] = {
            "n": len(sp), "both_ok": sum(a == b == "y" for a, b in sp), "one_says_wrong": sum(a != b for a, b in sp),
            "both_say_wrong": sum(a == b == "n" for a, b in sp), "kappa": kappa([a for a, _ in sp], [b for _, b in sp]),
            "note": "When almost every split is judged right, kappa is near zero even with high agreement "
                    "(the 'kappa paradox'); the counts are the useful figures."}
    return s


def c_pool():
    rows = []
    gold = {r["claim_id"]: r for r in read(os.path.join(BENCH, "benchmark_c", "labels", "pool_gold.csv"))}
    for r in read(os.path.join(BENCH, "benchmark_c", "labels", "pool_labels.csv")):
        if r["needs_label"] != "yes" or not r["label_1"] or not r["label_2"]:
            continue
        rows.append({"id": r["claim_id"], "a1": r["annotator_1"], "a2": r["annotator_2"], "l1": r["label_1"].upper(),
                     "l2": r["label_2"].upper(), "how": gold.get(r["claim_id"], {}).get("how", "agreed")})
    return summarise("Benchmark C claims that needed labels", rows, ["S", "C", "I"],
                     "The other 75 claims kept a label they already had (Benchmark B claims, or Benchmark A pair "
                     "labels made against one passage): see data/audit/c_lineage.csv.")


def citations():
    from openpyxl import load_workbook
    send = os.path.join(BENCH, "benchmark_b", "labels", "citations", "to_send")

    def sheet(name):
        ws = load_workbook(os.path.join(send, f"citations_{name}.xlsx"))["Citations"]
        return {r[0]: [str(v or "").strip().lower() for v in r[5:8]] for r in ws.iter_rows(min_row=2, values_only=True) if r[0]}

    a, b = sheet("hala"), sheet("leen")
    d = load_workbook(os.path.join(send, "decide_maria.xlsx"))["Citations"]
    decided = {r[0]: [str(v or "").strip().lower() for v in r[5:8]] for r in d.iter_rows(min_row=2, values_only=True) if r[0]}
    out = []
    for i, level in enumerate(("right leaflet", "right section", "passage supports the claim")):
        rows = [{"id": k, "a1": "hala", "a2": "leen", "l1": a[k][i], "l2": b[k][i],
                 "how": "third student (maria)" if a[k][i] != b[k][i] and decided.get(k, [""] * 3)[i] else "agreed"}
                for k in a if k in b]
        s = summarise(f"Citation check: {level}", rows, ["y", "n"])
        s["third_student_decisions"] = [{"claim_id": r["id"], "labels": f"{r['l1']} / {r['l2']}",
                                         "decided": decided.get(r["id"], [""] * 3)[i]} for r in rows if r["l1"] != r["l2"]]
        out.append(s)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    sets = [a_round1(),
            b_claims(os.path.join(BENCH, "benchmark_b", "labels", "claim_labels.csv"), "Benchmark B claims",
                     "D = the answer declines; X = not a claim. Labels judged with the question and the five passages."),
            b_claims(os.path.join(BENCH, "benchmark_b", "natural_set", "labels", "claim_labels.csv"),
                     "Natural set claims (stress test)"),
            c_pool()] + citations()
    json.dump(sets, open(os.path.join(OUT, "agreement_tables.json"), "w", encoding="utf-8"), indent=2)
    lines = ["# Agreement between the students (AUD-08)", "",
             "Made by `src/audit/agreement_tables.py` from the saved label files. Kappa is Cohen's kappa of the two "
             "first labels; positive specific agreement is 2a/(2a+b+c) for each label.", ""]
    for s in sets:
        lines += [f"## {s['set']}", "", f"n = {s['n']}, agreement {s['agreement']} ({s['agreement_pct']}%), kappa {s['kappa']}", ""]
        if s.get("note"):
            lines += [s["note"], ""]
        labs = list(s["contingency_rows_student_1_cols_student_2"])
        lines += ["| student 1 \\ student 2 | " + " | ".join(labs) + " |", "|---" * (len(labs) + 1) + "|"]
        for a in labs:
            lines.append(f"| {a} | " + " | ".join(str(s["contingency_rows_student_1_cols_student_2"][a][b]) for b in labs) + " |")
        lines += ["", "Positive specific agreement: " + ", ".join(
            f"{k} {v['agreement']} ({v['both']} both, {v['only_one']} one)" for k, v in s["positive_specific_agreement"].items()
            if v["both"] or v["only_one"]), "",
            "By pairing: " + "; ".join(f"{p}: {v['agreement']}, kappa {v['kappa']}" for p, v in s["by_pairing"].items()), "",
            "Disagreements decided: " + (", ".join(f"{k}: {v}" for k, v in s["disagreements_decided"].items()) or "none"), ""]
        if s.get("x_disagreements"):
            lines += ["X disagreements: " + "; ".join(f"{d['item_id']} {d['labels']} -> {d['decided']}" for d in s["x_disagreements"]), ""]
        if s.get("claim_splitting_check"):
            c = s["claim_splitting_check"]
            lines += [f"Claim-splitting check: {c['both_ok']}/{c['n']} both right, {c['one_says_wrong']} one student "
                      f"says wrong, {c['both_say_wrong']} both say wrong, kappa {c['kappa']}. {c['note']}", ""]
    open(os.path.join(OUT, "agreement_tables.md"), "w", encoding="utf-8").write("\n".join(lines))
    for s in sets:
        print(f"{s['set'][:45]:45} n={s['n']:3} agree {s['agreement']:8} kappa {s['kappa']}  pairs: "
              + "; ".join(f"{p} {v['kappa']}" for p, v in s['by_pairing'].items()))


if __name__ == "__main__":
    main()
