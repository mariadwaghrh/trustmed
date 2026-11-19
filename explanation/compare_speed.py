# D:\Trustmed\explanation\compare_speed.py
# =====================================================================
# Demo tool for the team: shows, step by step, how long one question takes on the laptop
# and (optionally) with the answer written on a Colab GPU. It is not part of the system and
# saves nothing. The reported speed results (RQ6) come from src/generate_speed_test.py on
# the laptop; this is for showing the difference live.
#
# Usage (from the project folder, in the trustmed_env terminal):
#   python explanation/compare_speed.py                                  laptop only, 3 questions
#   python explanation/compare_speed.py --colab https://xxxx.ngrok-free.dev
#   python explanation/compare_speed.py --colab https://xxxx.ngrok-free.dev --n 5
#
# The Colab link comes from explanation/colab_ollama_server.ipynb (step 4).
# =====================================================================
import os
import sys
import csv
import time
import argparse
import statistics

# The system's code lives in src/, one folder up from here.
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
sys.path.append(SRC)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

QUESTIONS_CSV = os.path.join(SRC, "..", "data", "benchmarks", "smoke_test_questions.csv")
STEPS = ["search", "read", "write", "guardrail", "total"]
STEP_NAMES = {
    "search": "1. Search the leaflets (PostgreSQL)",
    "read": "2. Llama reads the passages",
    "write": "3. Llama writes the answer",
    "guardrail": "4. Guardrail checks every claim",
    "total": "Whole question",
}


def load_questions(n):
    with open(QUESTIONS_CSV, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["expect"] == "answer"]
    return rows[:n]


def ask(q, retriever, generator, guardrail):
    """One question through the whole system, with the time of every step."""
    t0 = time.perf_counter()
    chunks = retriever.retrieve(q["question"], medicine=q["medicine"], top_k=3)
    t_search = time.perf_counter() - t0

    t_gen = time.perf_counter()
    gen = generator.generate_with_stats(q["question"], chunks)
    gen_wall = time.perf_counter() - t_gen
    # Reading = everything in the Llama call except writing (reading the passages, plus the
    # network trip for Colab). Measured by the clock: newer Ollama versions do not always
    # report the reading time themselves.
    t_read = max(gen_wall - gen["writing_sec"], 0.0)

    t1 = time.perf_counter()
    report = guardrail.verify_answer(gen["answer"], chunks)
    t_guard = time.perf_counter() - t1

    return {
        "search": t_search,
        "read": t_read,
        "write": gen["writing_sec"],
        "guardrail": t_guard,
        "total": time.perf_counter() - t0,
        "decision": report["final_action"],
        "tok_s": gen["writing_speed_tok_per_sec"],
    }


def run_on(label, generator, questions, retriever, guardrail):
    print("\n" + "=" * 78)
    print(f" {label}: {generator.base_url}")
    print("=" * 78)
    # Ollama remembers passages it read recently, so asking the same questions twice in a row makes
    # "reading" look free. Unloading the model first empties that memory: every run starts fresh.
    import httpx
    try:
        httpx.post(f"{generator.base_url}/api/generate", json={"model": generator.llm.model, "keep_alive": 0}, timeout=60)
    except httpx.HTTPError:
        pass
    # The first call loads the model into memory; it is shown but not counted.
    t = time.perf_counter()
    generator.generate_answer("warm-up", [{"medicine": "X", "section": "Section 1", "page": 1, "content": "x"}])
    print(f"   (loading the model into memory: {time.perf_counter() - t:.1f}s, not counted)")

    results = []
    for i, q in enumerate(questions, 1):
        r = ask(q, retriever, generator, guardrail)
        results.append(r)
        print(f"\n   Question {i}: {q['question']}")
        for s in STEPS:
            print(f"      {STEP_NAMES[s]:38} {r[s]:6.1f}s")
        print(f"      {'decision':38} {r['decision']}   (writing speed {r['tok_s']} tokens/s)")
    return results


def median(results, step):
    return statistics.median(r[step] for r in results)


def main():
    ap = argparse.ArgumentParser(description="Step-by-step run time: laptop vs Colab GPU.")
    ap.add_argument("--colab", help="the ngrok link printed by the Colab notebook (optional)")
    ap.add_argument("--n", type=int, default=3, help="how many questions (default 3, at most 7)")
    args = ap.parse_args()

    # Loaded once and shared, so both runs use the same search and guardrail.
    from retrieval import PostgresRetriever
    from generate import MedicalLLM
    from guardrail import NLIGuardrail
    t = time.perf_counter()
    retriever = PostgresRetriever()
    guardrail = NLIGuardrail()
    # The first search and the first guardrail check are slow (connections and models warming up),
    # so both are done once here and not counted.
    warm = retriever.retrieve("warm-up", medicine="Paracetamol", top_k=3)
    guardrail.verify_answer("Paracetamol is a medicine.", warm)
    print(f"\n(loading and warming up search and guardrail: {time.perf_counter() - t:.1f}s, once)")

    questions = load_questions(args.n)
    laptop = run_on("LAPTOP", MedicalLLM(base_url="http://localhost:11434"), questions, retriever, guardrail)
    colab = run_on("COLAB GPU", MedicalLLM(base_url=args.colab), questions, retriever, guardrail) if args.colab else None

    print("\n" + "=" * 78)
    print(f" SUMMARY: median of {len(questions)} questions, seconds")
    print("=" * 78)
    header = f"   {'step':38} {'laptop':>8}"
    if colab:
        header += f" {'Colab':>8} {'faster':>8}"
    print(header)
    for s in STEPS:
        line = f"   {STEP_NAMES[s]:38} {median(laptop, s):8.1f}"
        if colab:
            c = median(colab, s)
            line += f" {c:8.1f} {median(laptop, s) / c:7.1f}x" if c > 0.05 else f" {c:8.1f} {'-':>8}"
        print(line)
    if colab:
        same = sum(a["decision"] == b["decision"] for a, b in zip(laptop, colab))
        print(f"\n   Same decision on both: {same}/{len(questions)} questions.")
        print("   Search and the guardrail run on the laptop in both runs; only Llama moves to the GPU.")
    print("   Nothing was saved.")


if __name__ == "__main__":
    main()
