# D:\Trustmed\src\generate_speed_test.py
# =====================================================================
# قياس سرعة الجواب (Generate) على جهازك
#
# الموديل بيعمل شغلتين لكل سؤال:
#   1) بيقرأ القطع + السؤال        (prompt tokens)  -> "reading time"
#   2) بيكتب الجواب كلمة كلمة      (answer tokens)  -> "writing time"
#
# منجرب نفس الأسئلة مرة بـ 3 قطع ومرة بـ 5 قطع، عشان نعرف:
#   كم بيزيد الوقت لما نبعتله قطع أكتر؟
#
# ملاحظة مهمة: عدد القطع بالداتابيس (500 أو 5000) ما بيأثر على سرعة الجواب —
# الموديل دايماً بيشوف بس الـ k قطع اللي البحث جابها.
#
# التشغيل:   python src/generate_speed_test.py      (بياخد تقريباً 5-10 دقايق)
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

N_QUESTIONS = 4          # كم سؤال نجرب (كل سؤال بيتجرب مرتين: k=3 و k=5)
K_VALUES = [3, 5]
NS = 1e9                 # Ollama بيرجع الأوقات بالنانو ثانية


def timed_answer(generator, question, chunks):
    """بيرجع الجواب + أرقام السرعة من Ollama نفسه."""
    chain = generator.prompt_template | generator.llm
    t0 = time.perf_counter()
    resp = chain.invoke({"context": generator.format_context(chunks), "question": question})
    wall = time.perf_counter() - t0
    meta = getattr(resp, "response_metadata", {}) or {}
    prompt_tok = meta.get("prompt_eval_count") or 0
    answer_tok = meta.get("eval_count") or 0
    read_s = (meta.get("prompt_eval_duration") or 0) / NS
    write_s = (meta.get("eval_duration") or 0) / NS
    return {
        "answer": resp.content.strip(),
        "prompt_tokens": prompt_tok,
        "answer_tokens": answer_tok,
        "reading_sec": round(read_s, 1),
        "writing_sec": round(write_s, 1),
        "total_sec": round(wall, 1),
        "writing_speed_tok_per_sec": round(answer_tok / write_s, 2) if write_s else 0,
    }


def run():
    with open(QUESTIONS_CSV, encoding="utf-8") as f:
        questions = list(csv.DictReader(f))[:N_QUESTIONS]

    retriever = PostgresRetriever()
    generator = MedicalLLM()

    # تسخين: أول طلب بيحمّل الموديل بالذاكرة وبيكون أبطأ — ما منحسبه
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
