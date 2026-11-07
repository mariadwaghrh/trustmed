# D:\Trustmed\src\smoke_test.py
"""
Smoke test: 10 أسئلة ثابتة بتنشغّل بعد كل تعديل على الكود، عشان نعرف فوراً إذا انكسر شي.

هاد مش تقييم ومش benchmark: الأسئلة قليلة ومنقاة باليد، وما بنطلع منها أرقام للتقرير.
وظيفته وحدة: يقارن النتيجة هلأ بآخر نتيجة اعتمدناها (baseline) ويحكيلك شو تغيّر.

لكل سؤال بنفحص 3 أشياء:
  1. retrieval: هل الـ chunk اللي فيه الجواب ضمن أول k؟ وهل تغيّرت الـ chunks؟
  2. generation: هل تغيّر نص الجواب؟ (temperature 0 و seed 42، فالمفروض يضل نفسه)
  3. guardrail: هل القرار (RELEASE / ABSTAIN) زي المتوقع؟ وهل تغيّر عن الـ baseline؟

الأسئلة بـ data/benchmarks/smoke_test_questions.csv:
  - 7 إلهم جواب بالنشرة (expect = answer)، واحد منهم (s07) الـ retrieval ما بيلاقي جوابه لهلأ
  - 3 ما إلهم جواب (expect = abstain)، تأكدنا إنه النشرة ما بتحكي عنهم

الاستعمال:
  python src/smoke_test.py --fast            # retrieval بس: ثواني، بدون Ollama ولا NLI
  python src/smoke_test.py                   # الـ pipeline كامل (حوالي 5 دقايق على CPU)
  python src/smoke_test.py --save-baseline   # بنعتمد النتيجة هلأ كـ baseline (بس بعد ما نتأكد إنها صح)

Exit code: 0 إذا ما في تغيير عن الـ baseline، و 1 إذا في تغيير.
تغيير مش دايماً غلط: إذا صلّحنا شي وتحسّنت النتيجة، بنشغّل --save-baseline وبنعمل commit للـ baseline الجديد.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
QUESTIONS_CSV = os.path.join(BASE_DIR, "data", "benchmarks", "smoke_test_questions.csv")
BASELINE_JSON = os.path.join(BASE_DIR, "data", "benchmarks", "smoke_test_baseline.json")
TOP_K = 3

# الموديل حكى لحاله إنه المعلومة مش موجودة (قبل الـ guardrail)
DECLINE_PATTERN = re.compile(
    r"insufficient|does not (contain|mention|say|provide|include)|doesn't (contain|mention|say)|"
    r"not (mentioned|provided|stated|specified)|no information|cannot (answer|determine)",
    re.IGNORECASE,
)


def norm(text: str) -> str:
    """نفس retrieval_check.py: حروف صغيرة، بدون مسافات، وتوحيد علامات الاقتباس."""
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", "", text)


def gold_rank(chunks: list[dict], gold_phrases: list[str]) -> int:
    """ترتيب أول chunk فيه الجواب (1..k)، أو 0 إذا ما في."""
    for rank, c in enumerate(chunks, 1):
        if any(norm(p) in norm(c["content"]) for p in gold_phrases):
            return rank
    return 0


def fingerprint(chunk: dict) -> str:
    """هوية الـ chunk من محتواه، مش من الـ id بالداتابيس (الـ id ممكن يتغيّر إذا عبّينا الجدول من جديد)."""
    digest = hashlib.sha1(chunk["content"].encode("utf-8")).hexdigest()[:8]
    return f"{chunk['medicine']}|{chunk['section']}|p{chunk['page']}|{digest}"


def load_questions() -> list[dict]:
    with open(QUESTIONS_CSV, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["gold"] = [p.strip() for p in r["gold_phrases"].split("|") if p.strip()]
    return rows


def run_case(q, retriever, generator=None, guardrail=None) -> dict:
    out = {"id": q["id"], "medicine": q["medicine"], "expect": q["expect"]}

    t0 = time.perf_counter()
    chunks = retriever.retrieve(q["question"], medicine=q["medicine"], top_k=TOP_K)
    out["retrieval_sec"] = round(time.perf_counter() - t0, 2)
    out["chunks"] = [fingerprint(c) for c in chunks]
    out["gold_rank"] = gold_rank(chunks, q["gold"]) if q["gold"] else None

    if generator is None:
        return out

    t0 = time.perf_counter()
    try:
        answer = generator.generate_answer(question=q["question"], retrieved_chunks=chunks)
    except Exception as e:
        raise SystemExit(f"⛔ التوليد فشل ({type(e).__name__}: {e}). Ollama شغّال؟ جرّبي: ollama serve")
    out["generation_sec"] = round(time.perf_counter() - t0, 2)
    out["answer"] = answer
    out["model_declined"] = bool(DECLINE_PATTERN.search(answer))

    report = guardrail.verify_answer(draft_answer=answer, retrieved_chunks=chunks)
    out["guardrail_sec"] = report["guardrail_latency_sec"]
    out["decision"] = report["final_action"]
    out["overall_status"] = report["overall_status"]
    out["claims"] = [{"claim": c["claim"], "hypothesis": c.get("hypothesis", c["claim"]),
                      "status": c["status"], "E": c["E_score"], "C": c["C_score"]}
                     for c in report["claims_analysis"]]
    want = "RELEASE" if q["expect"] == "answer" else "ABSTAIN"
    out["as_expected"] = out["decision"] == want
    return out


def compare(now: dict, old: dict, fast: bool) -> list[str]:
    """شو تغيّر عن الـ baseline لهاد السؤال. الأوقات ما بتنقارن (بتتغير كل مرة)."""
    changes = []
    if now["gold_rank"] != old.get("gold_rank"):
        changes.append(f"gold rank: {old.get('gold_rank')} → {now['gold_rank']}")
    if now["chunks"] != old.get("chunks"):
        changes.append("الـ chunks المسترجعة تغيّرت")
    if fast:
        return changes
    if now["answer"] != old.get("answer"):
        changes.append("نص الجواب تغيّر")
    if now["decision"] != old.get("decision"):
        changes.append(f"القرار: {old.get('decision')} → {now['decision']}")
    old_statuses = [c["status"] for c in old.get("claims", [])]
    new_statuses = [c["status"] for c in now["claims"]]
    if new_statuses != old_statuses and now["answer"] == old.get("answer"):
        changes.append(f"حالة الـ claims: {old_statuses} → {new_statuses}")
    return changes


def short(text: str, n: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # الطباعة على Windows (cp1252) ما بتتحمل الإيموجي
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="retrieval بس، بدون توليد ولا guardrail")
    ap.add_argument("--save-baseline", action="store_true", help="اعتمدي النتيجة هلأ كـ baseline")
    args = ap.parse_args()
    if args.fast and args.save_baseline:
        raise SystemExit("⛔ الـ baseline لازم ينحفظ من تشغيل كامل، مش --fast.")

    questions = load_questions()
    from retrieval import PostgresRetriever
    retriever = PostgresRetriever()
    generator = guardrail = None
    if not args.fast:
        from generate import MedicalLLM
        from guardrail import NLIGuardrail
        generator = MedicalLLM()
        guardrail = NLIGuardrail()

    results = []
    t_all = time.perf_counter()
    for i, q in enumerate(questions, 1):
        print(f"  [{i}/{len(questions)}] {q['id']} {q['medicine']}...", flush=True)
        results.append(run_case(q, retriever, generator, guardrail))
    total = time.perf_counter() - t_all

    baseline = None
    if os.path.exists(BASELINE_JSON):
        with open(BASELINE_JSON, encoding="utf-8") as f:
            baseline = json.load(f)
    old_by_id = {r["id"]: r for r in baseline["results"]} if baseline else {}

    # ---------- الجدول ----------
    print(f"\nSmoke test ({'retrieval بس' if args.fast else 'الـ pipeline كامل'}) · {len(results)} سؤال · {total:.0f}s\n")
    header = f"  {'id':4} {'medicine':12} {'retrieval':12}"
    if not args.fast:
        header += f" {'decision':9} {'expected':9} {'claims':7}"
    print(header + "  vs baseline")
    all_changes = {}
    for r in results:
        if r["gold_rank"] is None:
            ret = "—"
        elif r["gold_rank"]:
            ret = f"✅ rank {r['gold_rank']}"
        else:
            ret = "❌ مش ضمن 3"
        line = f"  {r['id']:4} {r['medicine']:12} {ret:12}"
        if not args.fast:
            mark = "✅" if r["as_expected"] else "⚠️"
            line += f" {r['decision']:9} {mark} {r['expect']:6} {len(r['claims']):^7}"
        if r["id"] in old_by_id:
            ch = compare(r, old_by_id[r["id"]], args.fast)
            if ch:
                all_changes[r["id"]] = ch
            line += "  " + ("🔁 تغيّر" if ch else "نفسه")
        else:
            line += "  (جديد)"
        print(line)

    # ---------- ملخص ----------
    answerable = [r for r in results if r["gold_rank"] is not None]
    hits = sum(1 for r in answerable if r["gold_rank"])
    print(f"\n  retrieval: الجواب ضمن أول {TOP_K} بـ {hits}/{len(answerable)} سؤال")
    if not args.fast:
        ok = sum(r["as_expected"] for r in results)
        unans = [r for r in results if r["expect"] == "abstain"]
        print(f"  القرار زي المتوقع: {ok}/{len(results)}")
        print(f"  الموديل حكى لحاله إنه المعلومة مش موجودة: "
              f"{sum(r['model_declined'] for r in unans)}/{len(unans)} من الأسئلة اللي ما إلها جواب")
        for stage in ("retrieval_sec", "generation_sec", "guardrail_sec"):
            vals = sorted(r[stage] for r in results)
            print(f"  {stage:15} median {vals[len(vals) // 2]:.1f}s")

    # ---------- التغييرات ----------
    if baseline is None:
        print("\nℹ️ ما في baseline لسا. إذا النتيجة منطقية: python src/smoke_test.py --save-baseline")
    elif all_changes:
        print(f"\n🔁 تغييرات عن الـ baseline ({baseline['saved_at']}):")
        for qid, ch in all_changes.items():
            print(f"  {qid}: " + " · ".join(ch))
            new, old = next(r for r in results if r["id"] == qid), old_by_id[qid]
            if not args.fast and new["answer"] != old.get("answer"):
                print(f"      قبل: {short(old.get('answer', ''))}")
                print(f"      هلأ: {short(new['answer'])}")
        print("\n  إذا التغيير مقصود (صلّحنا شي)، اعتمديه: python src/smoke_test.py --save-baseline")
    else:
        print(f"\n✅ ما في ولا تغيير عن الـ baseline ({baseline['saved_at']}).")

    if args.save_baseline:
        with open(BASELINE_JSON, "w", encoding="utf-8") as f:
            json.dump({"saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
                       "top_k": TOP_K, "results": results}, f, indent=2, ensure_ascii=False)
        print(f"\n💾 انحفظ الـ baseline: {os.path.relpath(BASELINE_JSON, BASE_DIR)}")
        return 0
    return 1 if all_changes else 0


if __name__ == "__main__":
    sys.exit(main())
