# D:\Trustmed\src\audit\chronology.py
"""
Dated record of the choices and test runs (audit item AUD-05): when each setting was fixed and when each test
result was first written, read from the saved files themselves. The time is the "made" field the scripts write
where there is one, otherwise the time the file was last written (marked as such, because a later rewrite of the
same file would move it).

  python src/audit/chronology.py      # -> data/audit/selection_chronology.csv
"""
import csv
import json
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BENCH = os.path.join(ROOT, "data", "benchmarks")
OUT = os.path.join(ROOT, "data", "audit", "selection_chronology.csv")

STEPS = [
    ("retrieval settings: exact search, chunk text, k = 5 (Benchmark B dev)", "benchmark_b/results/decisions.json", "made"),
    ("NLI checkpoint, T, tau_e, tau_c (Benchmark A dev)", "benchmark_a/results/selection.json", None),
    ("Benchmark A test, run once", "benchmark_a/results/final_test.json", None),
    ("aggregation and evidence unit by the rule (Benchmark B dev): first passage, sentences",
     "benchmark_b/results/guard_choice_rule_top1.json", "made"),
    ("team decision: maximum over five whole passages, with the reason", "benchmark_b/results/guard_choice.json", "made"),
    ("Benchmark B test, run once", "benchmark_b/results/guard_test.json", "made"),
    ("same B test answers through the guardrail module of the running system", "benchmark_b/results/guard_test.json",
     "system_check_made"),
]


def main():
    rows = []
    for what, rel, field in STEPS:
        path = os.path.join(BENCH, rel)
        d = json.load(open(path, encoding="utf-8"))
        if field and isinstance(d, dict) and d.get(field):
            when, source = d[field].replace("T", " ")[:16], f"field '{field}'"
        else:
            when, source = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path))), "file time"
        rows.append({"when": when, "step": what, "file": "data/benchmarks/" + rel, "time_from": source})
    rows.sort(key=lambda r: r["when"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['when']}  {r['step']}  ({r['time_from']})")
    print(f"📄 {OUT}")


if __name__ == "__main__":
    main()
