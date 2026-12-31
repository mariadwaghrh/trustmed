# D:\Trustmed\src\timing_end_to_end.py
"""
End-to-end timing and memory of the whole pipeline on this laptop (audit item AUD-12, 31/12/2026).

Table 5.21 added the medians of separate stages that were measured on different question sets. Here every question
goes through retrieval -> generation -> guardrail in one run, and the total of each question is measured directly,
so p50 and p95 of the total are real values and not sums of medians.

Questions: the 20 retrieval pilot questions and the smoke-test questions that are not copies of them. None of them
is a Benchmark B question. Retrieval is over all leaflets (medicine = None), as in the benchmarks.

Cold and warm: before the first question the language model is unloaded from Ollama (keep_alive 0), so question 1
includes loading it again (and waking WSL if it was asleep); the others are warm. Both are reported.

Memory: every 0.5 s the resident memory is read of this Python process, of the Ollama server (ollama.exe), of the
process that runs the model (llama-server.exe) and of the WSL virtual machine that runs PostgreSQL (vmmemWSL); the
report gives the peak of each and the peak of their sum at the same moment (concurrent peak), not a sum of separate
peaks.

WSL: retrieval.py keeps WSL awake for 5 minutes only. The interface restarts that every 4 minutes
(app.py, keep_database_awake); --keep-awake does the same here, so the run matches the interface. Without it, the
first search after WSL has stopped waits about 25 s for PostgreSQL (run 1, 31/12/2026).

  python src/timing_end_to_end.py --keep-awake            # as the interface runs (run 2)
  python src/timing_end_to_end.py --out-suffix _run1      # as the benchmarks ran
"""
import argparse
import csv
import json
import math
import os
import sys
import threading
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402

from helpers.config import settings  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "data", "benchmarks")
GROUPS = {"python": None, "ollama_server": "ollama.exe", "model_runner": "llama-server.exe", "wsl_vm": "vmmemwsl"}


def questions():
    rows, seen = [], set()
    for name, id_col in (("retrieval_pilot_questions.csv", "qid"), ("smoke_test_questions.csv", "id")):
        with open(os.path.join(BENCH, name), encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                q = " ".join(r["question"].split())
                if q.lower() not in seen:
                    seen.add(q.lower())
                    rows.append({"id": r[id_col], "question": q})
    return rows


class MemoryWatch:
    """Samples the resident memory of every process of the pipeline; keeps per-group and concurrent peaks."""

    def __init__(self):
        self.me = psutil.Process()
        self.peak = {g: 0 for g in GROUPS}
        self.peak_sum = 0
        self.stop = threading.Event()

    def sample(self):
        now = {g: 0 for g in GROUPS}
        now["python"] = self.me.memory_info().rss
        for p in psutil.process_iter(["name"]):
            n = (p.info["name"] or "").lower()
            for g, name in GROUPS.items():
                if name and n == name:
                    try:
                        now[g] += p.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
        return now

    def run(self):
        while not self.stop.is_set():
            now = self.sample()
            for g, v in now.items():
                self.peak[g] = max(self.peak[g], v)
            self.peak_sum = max(self.peak_sum, sum(now.values()))
            time.sleep(0.5)


def pct(values, q):
    v = sorted(values)
    return float(v[max(0, math.ceil(q * len(v)) - 1)]) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-awake", action="store_true", help="keep WSL awake as the interface does")
    ap.add_argument("--out-suffix", default="", help="added to the output file names")
    args = ap.parse_args()
    out_csv = os.path.join(BENCH, f"end_to_end_timing{args.out_suffix}.csv")
    out_json = os.path.join(BENCH, f"end_to_end_timing{args.out_suffix}.json")
    qs = questions()
    watch = MemoryWatch()
    threading.Thread(target=watch.run, daemon=True).start()

    from retrieval import PostgresRetriever
    from generate import MedicalLLM
    from guardrail import NLIGuardrail
    retriever, generator = PostgresRetriever(), MedicalLLM()
    guard = NLIGuardrail(tau_e=settings.TAU_E, tau_c=settings.TAU_C, temperature=settings.NLI_TEMPERATURE,
                         aggregation=settings.NLI_AGGREGATION)

    if args.keep_awake:
        def keep():
            while True:
                time.sleep(240)
                retriever.wsl_ip = retriever._ensure_wsl_postgres()
        threading.Thread(target=keep, daemon=True).start()

    # cold start for question 1: the language model is taken out of memory first
    httpx.post(f"{generator.base_url}/api/generate", json={"model": settings.LLM_MODEL_NAME, "keep_alive": 0}, timeout=60)
    time.sleep(3)

    rows = []
    for i, q in enumerate(qs):
        t0 = time.perf_counter()
        chunks = retriever.retrieve(q["question"], medicine=None, top_k=settings.TOP_K)
        t1 = time.perf_counter()
        draft = generator.generate_with_stats(q["question"], chunks)
        t2 = time.perf_counter()
        report = guard.verify_answer(draft["answer"], chunks)
        t3 = time.perf_counter()
        rows.append({"id": q["id"], "cold": i == 0, "retrieval_sec": round(t1 - t0, 3),
                     "generation_sec": round(t2 - t1, 3), "guardrail_sec": round(t3 - t2, 3),
                     "total_sec": round(t3 - t0, 3), "answer_tokens": draft.get("answer_tokens"),
                     "claims": report["claim_count"], "decision": report["final_action"]})
        print(f"{i + 1:2}/{len(qs)} {q['id']:4} total {t3 - t0:6.1f}s (search {t1 - t0:5.1f}, draft {t2 - t1:5.1f}, "
              f"check {t3 - t2:4.1f}) {report['final_action']}")
    watch.stop.set()
    time.sleep(0.6)

    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def stats(sel):
        out = {}
        for k in ("retrieval_sec", "generation_sec", "guardrail_sec", "total_sec"):
            v = [r[k] for r in sel]
            out[k] = {"p50": float(np.median(v)), "p95": pct(v, 0.95), "max": max(v)}
        return out

    warm = [r for r in rows if not r["cold"]]
    summary = {
        "made": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "machine": {"cpu": f"{psutil.cpu_count(logical=False)} cores / {psutil.cpu_count()} threads",
                    "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 1), "gpu": "none used"},
        "settings": {"llm": settings.LLM_MODEL_NAME, "k": settings.TOP_K, "nli": settings.NLI_MODEL_NAME,
                     "retrieval": "all leaflets (medicine = None)", "wsl_kept_awake": args.keep_awake},
        "n_questions": len(rows), "n_warm": len(warm),
        "cold_first_question": rows[0],
        "warm": stats(warm), "all": stats(rows),
        "memory_mb": {**{f"{g}_peak": round(v / 2 ** 20) for g, v in watch.peak.items()},
                      "concurrent_peak_sum": round(watch.peak_sum / 2 ** 20)},
        "decisions": {d: sum(r["decision"] == d for r in rows) for d in ("RELEASE", "ABSTAIN")},
    }
    json.dump(summary, open(out_json, "w", encoding="utf-8"), indent=2)
    print(json.dumps({k: summary[k] for k in ("warm", "memory_mb", "decisions")}, indent=1))
    print(f"📄 {out_csv}\n📄 {out_json}")


if __name__ == "__main__":
    main()
