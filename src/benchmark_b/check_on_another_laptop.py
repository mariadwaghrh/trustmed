"""
Repeat the Benchmark B and C guardrail scoring on another computer and compare it with the saved run.

It scores the same 11,606 (premise, hypothesis) pairs that were scored on the Colab GPU (gpu_job.json, made by
guard_benchmark_b.py gpu-job), with the same model and settings, on this computer's CPU (or GPU if it has one).
Nothing official is overwritten: the scores go to gpu_job_scores_<name>.csv.

  python src/benchmark_b/check_on_another_laptop.py --name hala            # score (about 2 hours on a CPU; it can be
                                                                           # stopped and started again, it goes on)
  python src/benchmark_b/check_on_another_laptop.py --name hala --compare  # compare with the saved scores

The comparison prints the largest logit difference and how many pairs get the same guardrail status
(supported / contradicted / insufficient) with the chosen temperature and thresholds.
"""

import argparse
import csv
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "data", "benchmarks", "benchmark_b", "results")
JOB = os.path.join(OUT, "gpu_job.json")
SAVED = os.path.join(OUT, "gpu_job_scores.csv")
SELECTION = os.path.join(ROOT, "data", "benchmarks", "benchmark_a", "results", "selection.json")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def score(path):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    job = json.load(open(JOB, encoding="utf-8"))
    P, H, pairs = job["premises"], job["hypotheses"], job["pairs"]
    done = 0
    if os.path.exists(path):
        done = sum(1 for _ in open(path, encoding="utf-8")) - 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(job["model"])
    m = AutoModelForSequenceClassification.from_pretrained(job["model"]).to(dev).eval()
    lab = {v.lower(): int(k) for k, v in m.config.id2label.items()}
    order = [lab["entailment"], lab["contradiction"], lab["neutral"]]
    torch.manual_seed(42)
    print(f"🧪 {len(pairs)} pairs on {dev}, {max(done, 0)} already done")
    t0 = time.time()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if done <= 0:
            w.writerow(["pair", "e", "c", "n", "tokens"])
            done = 0
        for i in range(done, len(pairs)):
            p, h = pairs[i]
            x = tok(P[p], H[h], truncation=True, max_length=512, return_tensors="pt").to(dev)
            n = len(tok(P[p], H[h], truncation=False)["input_ids"])
            with torch.no_grad():
                z = m(**x).logits[0]
            w.writerow([i] + [round(float(z[j]), 6) for j in order] + [n])
            if (i + 1) % 200 == 0:
                f.flush()
                left = (time.time() - t0) / (i + 1 - done) * (len(pairs) - i - 1)
                print(f"  {i + 1}/{len(pairs)}   about {left / 60:.0f} min left", flush=True)
    print(f"✅ done: {path}")


def compare(path):
    import math
    sel = json.load(open(SELECTION, encoding="utf-8"))
    t, te, tc = sel["temperature"], sel["tau_e"], sel["tau_c"]

    def status(e, c, n):
        z = [e / t, c / t, n / t]
        mx = max(z)
        ex = [math.exp(v - mx) for v in z]
        pe, pc = ex[0] / sum(ex), ex[1] / sum(ex)
        return "C" if pc >= tc else ("S" if pe >= te else "I")

    a = {r["pair"]: r for r in csv.DictReader(open(SAVED, encoding="utf-8"))}
    b = {r["pair"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
    if len(b) < len(a):
        print(f"⚠️ only {len(b)} of {len(a)} pairs are scored yet")
    biggest, same, tok = 0.0, 0, 0
    for k, r in b.items():
        s = a[k]
        x = [float(r[q]) for q in "ecn"]
        y = [float(s[q]) for q in "ecn"]
        biggest = max(biggest, max(abs(u - v) for u, v in zip(x, y)))
        same += status(*x) == status(*y)
        tok += r["tokens"] != s["tokens"]
    print(f"pairs compared:            {len(b)}")
    print(f"largest logit difference:  {biggest:.5f}")
    print(f"same guardrail status:     {same}/{len(b)}")
    print(f"different token counts:    {tok}")
    print("✅ the same results" if same == len(b) and tok == 0 else "⚠️ some pairs differ: send this output to Maria")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="your name, used in the output file name")
    ap.add_argument("--compare", action="store_true", help="compare your scores with the saved ones")
    a = ap.parse_args()
    out = os.path.join(OUT, f"gpu_job_scores_{a.name.lower()}.csv")
    compare(out) if a.compare else score(out)
