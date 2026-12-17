# D:\Trustmed\src\generate_speed_test.py
# =====================================================================
# Measures how fast answers are generated on this computer
#
# For each question the model does two jobs:
#   1) reads the passages + the question   (prompt tokens)  -> "reading time"
#   2) writes the answer word by word      (answer tokens)  -> "writing time"
#
# The same questions are tried once with 3 passages and once with 5, to find out:
#   how much longer does it take when we send more passages?
#
# Note: the number of chunks in the database (500 or 5000) does not affect the answer speed:
# the model only ever sees the k passages that the search returned.
#
# Usage:   python src/generate_speed_test.py      (takes about 5-10 minutes)
# =====================================================================
import os
import csv
import sys
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from retrieval import PostgresRetriever
from generate import MedicalLLM

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
QUESTIONS_CSV = os.path.join(BASE_DIR, "data", "benchmarks", "retrieval_pilot_questions.csv")
RESULTS_CSV = os.path.join(BASE_DIR, "data", "benchmarks", "generate_speed_results.csv")

N_QUESTIONS = 4          # how many questions to try (each one runs twice: k=3 and k=5)
K_VALUES = [3, 5]
NS = 1e9                 # Ollama reports durations in nanoseconds


def timed_answer(generator, question, chunks):
    """The answer plus Ollama's own speed numbers (now computed inside generate.py, so both scripts agree)."""
    r = generator.generate_with_stats(question, chunks)
    for extra in ("hit_length_cap", "dropped_text"):   # keep the same CSV columns as before
        r.pop(extra, None)
    return r


def run():
    with open(QUESTIONS_CSV, encoding="utf-8") as f:
        questions = list(csv.DictReader(f))[:N_QUESTIONS]

    retriever = PostgresRetriever()
    generator = MedicalLLM()

    # Warm-up: the first request loads the model into memory and is slower, so it is not counted
    print("🔥 Warm-up (loading the model into memory, not counted)...")
    warm = retriever.retrieve(questions[0]["question"], medicine=questions[0]["medicine"], top_k=1)
    timed_answer(generator, "Say OK.", warm)

    rows = []
    for q in questions:
        for k in K_VALUES:
            chunks = retriever.retrieve(q["question"], medicine=q["medicine"], top_k=k)
            print(f"⏱️  {q['qid']} k={k} ...", end=" ", flush=True)
            r = timed_answer(generator, q["question"], chunks)
            print(f"{r['total_sec']}s")
            rows.append({"qid": q["qid"], "k": k, "question": q["question"], **r})

    print("\n" + "=" * 86)
    print(f"{'ID':4s} {'k':>2s} {'chunk tokens in':>16s} {'answer tokens':>14s} {'reading':>9s} {'writing':>9s} {'TOTAL':>8s}")
    print("=" * 86)
    for r in rows:
        print(f"{r['qid']:4s} {r['k']:2d} {r['prompt_tokens']:16d} {r['answer_tokens']:14d} "
              f"{r['reading_sec']:8.1f}s {r['writing_sec']:8.1f}s {r['total_sec']:7.1f}s")

    print("\n📊 Average per question:")
    for k in K_VALUES:
        sub = [r for r in rows if r["k"] == k]
        avg = lambda key: sum(r[key] for r in sub) / len(sub)
        print(f"   k={k}:  input {avg('prompt_tokens'):.0f} tokens | reading {avg('reading_sec'):.1f}s | "
              f"writing {avg('writing_sec'):.1f}s | TOTAL {avg('total_sec'):.1f}s | "
              f"writing speed {avg('writing_speed_tok_per_sec'):.2f} tok/s")
    total_100 = sum(r["total_sec"] for r in rows if r["k"] == 3) / max(1, len([r for r in rows if r["k"] == 3])) * 100 / 60
    print(f"\n   ≈ time for 100 questions (Benchmark B) at k=3: {total_100:.0f} minutes")

    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n💾 Saved (with the answers): {RESULTS_CSV}")


if __name__ == "__main__":
    run()
