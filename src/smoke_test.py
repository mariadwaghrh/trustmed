# D:\Trustmed\src\smoke_test.py
"""
Smoke test: 10 fixed questions to run after every code change, so we know at once if something broke.

This is not an evaluation or a benchmark: the questions are few and hand-picked, and no number from it goes in the report.
It has one job: compare the result now with the last result we accepted (the baseline) and say what changed.

For each question it checks 3 things:
  1. retrieval: is the chunk with the answer in the first k? Did the chunks change?
  2. generation: did the answer text change? (temperature 0 and seed 42, so it should stay the same)
  3. guardrail: is the decision (RELEASE / ABSTAIN) the expected one? Did it change from the baseline?

The questions are in data/benchmarks/smoke_test_questions.csv:
  - 7 have an answer in the leaflet (expect = answer); for one of them (s07) the retrieval does not find the answer yet
  - 3 have no answer (expect = abstain); we checked that the leaflet does not cover them

Usage:
  python src/smoke_test.py --fast            # retrieval only: seconds, without Ollama or the NLI model
  python src/smoke_test.py                   # the full pipeline (about 5 minutes on CPU)
  python src/smoke_test.py --save-baseline   # accept the result now as the baseline (only after checking that it is right)

Exit code: 0 if nothing changed from the baseline, 1 if something changed.
A change is not always wrong: if we fixed something and the result improved, run --save-baseline and commit the new baseline.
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

# The model itself said that the information is not there (before the guardrail)
DECLINE_PATTERN = re.compile(
    r"insufficient|does not (contain|mention|say|provide|include)|doesn't (contain|mention|say)|"
    r"not (mentioned|provided|stated|specified)|no information|cannot (answer|determine)",
    re.IGNORECASE,
)


def norm(text: str) -> str:
    """Same as retrieval_check.py: lower case, no spaces, one style of quotation mark."""
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", "", text)


def gold_rank(chunks: list[dict], gold_phrases: list[str]) -> int:
    """Rank of the first chunk that holds the answer (1..k), or 0 if there is none."""
    for rank, c in enumerate(chunks, 1):
        if any(norm(p) in norm(c["content"]) for p in gold_phrases):
            return rank
    return 0


def fingerprint(chunk: dict) -> str:
    """Identifies a chunk by its content, not by its database id (the id can change when the table is filled again)."""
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
        raise SystemExit(f"⛔ Generation failed ({type(e).__name__}: {e}). Is Ollama running? Try: ollama serve")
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
    """What changed from the baseline for this question. Times are not compared (they change every run)."""
    changes = []
    if now["gold_rank"] != old.get("gold_rank"):
        changes.append(f"gold rank: {old.get('gold_rank')} → {now['gold_rank']}")
    if now["chunks"] != old.get("chunks"):
        changes.append("the retrieved chunks changed")
    if fast:
        return changes
    if now["answer"] != old.get("answer"):
        changes.append("the answer text changed")
    if now["decision"] != old.get("decision"):
        changes.append(f"decision: {old.get('decision')} → {now['decision']}")
    old_statuses = [c["status"] for c in old.get("claims", [])]
    new_statuses = [c["status"] for c in now["claims"]]
    if new_statuses != old_statuses and now["answer"] == old.get("answer"):
        changes.append(f"claim statuses: {old_statuses} → {new_statuses}")
    return changes


def short(text: str, n: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # The Windows console (cp1252) cannot print emoji
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="retrieval only, without generation or the guardrail")
    ap.add_argument("--save-baseline", action="store_true", help="accept the result now as the baseline")
    args = ap.parse_args()
    if args.fast and args.save_baseline:
        raise SystemExit("⛔ The baseline must be saved from a full run, not --fast.")

    questions = load_questions()
    from retrieval import PostgresRetriever
    retriever = PostgresRetriever()
    generator = guardrail = None
    if not args.fast:
        from generate import MedicalLLM
        from guardrail import NLIGuardrail
        from helpers.config import settings
        generator = MedicalLLM()
        # the settings chosen on the Benchmark A and B dev data, as in the web interface
        guardrail = NLIGuardrail(tau_e=settings.TAU_E, tau_c=settings.TAU_C,
                                 temperature=settings.NLI_TEMPERATURE, aggregation=settings.NLI_AGGREGATION)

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

    # ---------- table ----------
    print(f"\nSmoke test ({'retrieval only' if args.fast else 'full pipeline'}) · {len(results)} questions · {total:.0f}s\n")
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
            ret = "❌ not in top 3"
        line = f"  {r['id']:4} {r['medicine']:12} {ret:12}"
        if not args.fast:
            mark = "✅" if r["as_expected"] else "⚠️"
            line += f" {r['decision']:9} {mark} {r['expect']:6} {len(r['claims']):^7}"
        if r["id"] in old_by_id:
            ch = compare(r, old_by_id[r["id"]], args.fast)
            if ch:
                all_changes[r["id"]] = ch
            line += "  " + ("🔁 changed" if ch else "same")
        else:
            line += "  (new)"
        print(line)

    # ---------- summary ----------
    answerable = [r for r in results if r["gold_rank"] is not None]
    hits = sum(1 for r in answerable if r["gold_rank"])
    print(f"\n  retrieval: the answer is in the top {TOP_K} for {hits}/{len(answerable)} questions")
    if not args.fast:
        ok = sum(r["as_expected"] for r in results)
        unans = [r for r in results if r["expect"] == "abstain"]
        print(f"  decision as expected: {ok}/{len(results)}")
        print(f"  the model itself said the information is missing: "
              f"{sum(r['model_declined'] for r in unans)}/{len(unans)} of the questions without an answer")
        for stage in ("retrieval_sec", "generation_sec", "guardrail_sec"):
            vals = sorted(r[stage] for r in results)
            print(f"  {stage:15} median {vals[len(vals) // 2]:.1f}s")

    # ---------- changes ----------
    if baseline is None:
        print("\nℹ️ No baseline yet. If the result makes sense: python src/smoke_test.py --save-baseline")
    elif all_changes:
        print(f"\n🔁 Changes from the baseline ({baseline['saved_at']}):")
        for qid, ch in all_changes.items():
            print(f"  {qid}: " + " · ".join(ch))
            new, old = next(r for r in results if r["id"] == qid), old_by_id[qid]
            if not args.fast and new["answer"] != old.get("answer"):
                print(f"      before: {short(old.get('answer', ''))}")
                print(f"      now:    {short(new['answer'])}")
        print("\n  If the change is intended (we fixed something), accept it: python src/smoke_test.py --save-baseline")
    else:
        print(f"\n✅ Nothing changed from the baseline ({baseline['saved_at']}).")

    if args.save_baseline:
        with open(BASELINE_JSON, "w", encoding="utf-8") as f:
            json.dump({"saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
                       "top_k": TOP_K, "results": results}, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Baseline saved: {os.path.relpath(BASELINE_JSON, BASE_DIR)}")
        return 0
    return 1 if all_changes else 0


if __name__ == "__main__":
    sys.exit(main())
