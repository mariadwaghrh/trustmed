# D:\Trustmed\explanation\run_status.py
"""
A live page that shows where the guardrail runs stand (explanation only, not part of the system).

  python explanation/run_status.py          # writes explanation/run_status.html every 20 s, until stopped
  python explanation/run_status.py --once   # writes it once

It only reads the result files of each step, so it costs almost no CPU and cannot change any result.
Open run_status.html in the browser: it reloads itself.
"""
import argparse
import datetime
import html
import json
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, "data", "benchmarks")
OUT = os.path.join(ROOT, "explanation", "run_status.html")
A_RES = os.path.join(B, "benchmark_a", "results")

STEPS = [
    ("A1", "Benchmark A: score all 263 pairs (base model)", os.path.join(A_RES, "scores_cross-encoder-nli-deberta-v3-base.csv"), 264),
    ("A2", "Benchmark A: score all 263 pairs (small model)", os.path.join(A_RES, "scores_cross-encoder-nli-deberta-v3-small.csv"), 264),
    ("A3", "Choose model, temperature and thresholds (A dev)", os.path.join(A_RES, "selection.json"), None),
    ("A4", "Final test on A test (once)", os.path.join(A_RES, "final_test.json"), None),
    ("B1", "Benchmark B: score every claim and passage", os.path.join(B, "benchmark_b", "results", "guard_scores.jsonl"), 100),
    ("B2", "Choose aggregation and evidence unit (B dev)", os.path.join(B, "benchmark_b", "results", "guard_choice.json"), None),
    ("B3", "Benchmark B test answers + time and memory (once)", os.path.join(B, "benchmark_b", "results", "guard_test.json"), None),
    ("C1", "Benchmark C: claim-level against whole-answer (once)", os.path.join(B, "benchmark_c", "results", "result.json"), None),
]


def lines(path):
    try:
        with open(path, encoding="utf-8-sig") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def load(path):
    try:
        return json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return None


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def results():
    """Short result lines for the steps that are done."""
    out = []
    s = load(STEPS[2][2])
    if s:
        op = s.get("dev_operating_point") or {}
        out.append(("A dev (choice)", f"model {s['model'].split('/')[-1]}, T = {s['temperature']:.2f}, "
                                      f"τe = {s['tau_e']}, τc = {s['tau_c']} → false-accept {pct(op.get('false_accept_rate'))}, "
                                      f"false-reject {pct(op.get('false_reject_rate'))}, "
                                      f"contradiction recall {pct(op.get('contradiction_recall'))}"))
    t = load(STEPS[3][2])
    if t:
        m = t.get("overall") or {}
        fa = m.get("false_accept_rate")
        fr = m.get("false_reject_rate")
        cr = m.get("contradiction_recall")
        out.append(("A test (final)", f"false-accept {pct(fa)}, false-reject {pct(fr)}, contradiction recall {pct(cr)}"))
    c = load(STEPS[5][2])
    if c:
        out.append(("B dev (choice)", f"aggregation {c['aggregation']}, evidence unit {c['unit']}"))
    bt = load(STEPS[6][2])
    if bt:
        a = bt["answers"]
        out.append(("B test answers", " | ".join(
            f"{name}: {a[k]['failing_released']}/{a[k].get('failing_total', 0)} failing released, "
            f"{a[k]['supported_withheld']}/{a[k].get('supported_total', 0)} good withheld"
            for k, name in (("unguarded", "unguarded"), ("whole", "whole-answer"), ("claim", "claim-level")))))
        sc = bt.get("system_check")
        if isinstance(sc, dict):
            out.append(("Guardrail time", f"median {sc['median_sec']:.1f} s per answer (p95 {sc['p95_sec']:.1f} s), "
                                          f"peak memory {sc['peak_rss_mb']:.0f} MB"))
    r = load(STEPS[7][2])
    if r:
        tb = r["table"]
        f, s2 = tb.get("all_failing", {}), tb.get("supported", {})
        out.append(("Benchmark C", f"failing answers caught: whole-answer {f.get('whole')}/{f.get('answers')}, "
                                   f"claim-level {f.get('claim')}/{f.get('answers')} | good answers withheld: "
                                   f"whole {s2.get('whole')}/{s2.get('answers')}, claim {s2.get('claim')}/{s2.get('answers')}"))
    return out


def page():
    rows, running_shown = [], False
    for sid, name, path, total in STEPS:
        n = lines(path) if total else 0
        if os.path.exists(path) and (not total or n >= total):
            icon, state = "✅", "done " + datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime("%H:%M")
        elif os.path.exists(path) and total:
            icon, state = "🔄", f"running: {n - (1 if path.endswith('.csv') else 0)} of {total - (1 if path.endswith('.csv') else 0)}"
            running_shown = True
        elif not running_shown:
            icon, state, running_shown = "🔄", "running or next", True
        else:
            icon, state = "⏳", "waiting"
        rows.append(f"<tr><td>{icon}</td><td>{sid}</td><td>{html.escape(name)}</td><td>{state}</td></tr>")
    res = "".join(f"<tr><td><b>{html.escape(k)}</b></td><td>{html.escape(v)}</td></tr>" for k, v in results()) \
        or "<tr><td colspan=2>No results yet.</td></tr>"
    now = datetime.datetime.now().strftime("%d/%m %H:%M:%S")
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="20">
<title>TrustMed runs</title><style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:30px;color:#1f2937}} h1{{color:#1e3a8a;margin:0}}
.sub{{color:#6b7280;margin:4px 0 20px}} table{{border-collapse:collapse;width:100%;max-width:1000px;margin-bottom:26px}}
td,th{{padding:9px 12px;border-bottom:1px solid #e5e7eb;text-align:left;font-size:16px;vertical-align:top}}
th{{background:#1e3a8a;color:#fff}} .warn{{background:#fff7d6;padding:12px 16px;border-radius:10px;max-width:975px}}
</style></head><body>
<h1>TrustMed: guardrail runs</h1><div class="sub">Updated {now} · reloads every 20 seconds</div>
<table><tr><th></th><th>Step</th><th>What</th><th>State</th></tr>{''.join(rows)}</table>
<h2>Results so far</h2><table>{res}</table>
<div class="warn">⚠️ Keep the laptop free while steps run: the times are measured. Official numbers come from the laptop.</div>
</body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true")
    once = ap.parse_args().once
    while True:
        tmp = OUT + ".tmp"
        open(tmp, "w", encoding="utf-8").write(page())
        os.replace(tmp, OUT)
        if once:
            break
        time.sleep(20)
