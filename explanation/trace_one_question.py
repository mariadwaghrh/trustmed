# D:\Trustmed\explanation\trace_one_question.py
"""
Team study tool (not part of the system): follow ONE question through the whole of TrustMed and save
what every script produced, so the journey can be read step by step (see journey_of_a_question.pdf).

  python explanation/trace_one_question.py
  python explanation/trace_one_question.py --question "..." --medicine Nitrofurantoin --phrase "with food or milk"

--phrase is a few words from the leaflet that the answer should come from; it is used to show which
chunk holds the answer and what the PDF page said before ingestion.
Writes explanation/journey/trace.json. Needs Ollama running and PostgreSQL in WSL.
"""
import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from helpers.config import settings  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", default="Can I take nitrofurantoin on an empty stomach?")
    ap.add_argument("--medicine", default="Nitrofurantoin")
    ap.add_argument("--phrase", default="should always be taken with food or milk")
    ap.add_argument("--k", type=int, default=settings.TOP_K)
    a = ap.parse_args()
    t = {"question": a.question, "medicine": a.medicine, "k": a.k}

    # Stage A, step 1: the leaflet in the manifest (build_corpus.py)
    man = list(csv.DictReader(open(os.path.join(BASE, "data", "medical", "raw", "manifest.csv"), encoding="utf-8-sig")))
    row = next(r for r in man if a.medicine.lower() in r["medicine_name"].lower())
    t["manifest"] = {k: row[k] for k in ("filename", "medicine_name", "therapeutic_class", "marketing_authorisation_holder",
                                         "pl_number", "revision_date", "source_url", "sha256")}

    # Stage A, step 2: the raw PDF text around the phrase (what PyMuPDF sees before ingestion.py cleans it)
    import pymupdf
    pdf = pymupdf.open(os.path.join(BASE, "data", "medical", "raw", row["filename"]))
    t["pdf_pages"] = len(pdf)
    for i, page in enumerate(pdf, 1):
        raw = page.get_text()
        j = " ".join(raw.split()).lower().find(a.phrase.lower())
        if j >= 0:
            flat = " ".join(raw.split())
            t["pdf_raw"] = {"page": i, "text": flat[max(0, j - 350): j + 250]}
            break

    # Stage A, step 3: the chunk that holds the phrase (ingestion.py output)
    chunks = json.load(open(os.path.join(BASE, "data", "medical", "processed", "trustmed_leaflets_chunks.json"), encoding="utf-8"))
    mine = [c for c in chunks if c["medicine"].lower() == a.medicine.lower()]
    t["leaflet_chunks"] = len(mine)
    t["leaflet_sections"] = {}
    for c in mine:
        t["leaflet_sections"][c["section"]] = t["leaflet_sections"].get(c["section"], 0) + 1
    gold = [c for c in mine if a.phrase.lower() in " ".join(c["content"].split()).lower()]
    if gold:
        g = gold[0]
        t["gold_chunk"] = {k: g.get(k) for k in ("section", "page", "page_end", "revision_date", "token_count", "content")}
        t["gold_chunk"]["index_in_leaflet"] = mine.index(g)

    # Stage A, step 4: the embedding of that chunk (populate_postgres.py)
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
    if gold:
        v = emb.encode(gold[0]["content"], normalize_embeddings=True)
        t["embedding"] = {"dims": len(v), "first": [round(float(x), 4) for x in v[:6]]}

    # Stage B, step 5: retrieval (retrieval.py)
    from retrieval import PostgresRetriever
    r = PostgresRetriever()
    q = emb.encode(a.question, normalize_embeddings=True)
    t["question_embedding_first"] = [round(float(x), 4) for x in q[:6]]
    t0 = time.perf_counter()
    got = r.retrieve(a.question, medicine=a.medicine, top_k=a.k)
    t["retrieval_sec"] = round(time.perf_counter() - t0, 2)
    t["retrieved"] = [{k: c[k] for k in ("id", "medicine", "section", "page", "similarity", "revision_date", "content")} for c in got]
    for c in t["retrieved"]:
        c["has_answer"] = a.phrase.lower() in " ".join(c["content"].split()).lower()

    # Stage B, step 6: generation (generate.py)
    from generate import MedicalLLM, SYSTEM_PROMPT
    llm = MedicalLLM()
    t["system_prompt"] = SYSTEM_PROMPT
    t["context_as_sent"] = llm.format_context(got)
    t["generation"] = llm.generate_with_stats(a.question, got)

    # Stage C, step 7: claim-level check (guardrail.py)
    from guardrail import NLIGuardrail
    gr = NLIGuardrail(tau_e=settings.TAU_E, tau_c=settings.TAU_C)
    rep = gr.verify_answer(t["generation"]["answer"], got)
    t["guardrail"] = {
        "final_action": rep["final_action"], "overall_status": rep["overall_status"],
        "user_response": rep["user_response"], "thresholds": rep.get("thresholds"),
        "latency_sec": rep["guardrail_latency_sec"],
        "claims": [{"claim": c["claim"], "hypothesis": c["hypothesis"], "status": c["status"], "action": c["action"],
                    "E": c["E_score"], "C": c["C_score"], "N": c["N_score"],
                    "citation": {k: c.get("citation", {}).get(k) for k in ("medicine", "section", "page", "revision_date")},
                    "pairs": [{"chunk_id": p["chunk_id"], "E": round(p["entailment"], 3), "C": round(p["contradiction"], 3),
                               "N": round(p["neutral"], 3)} for p in c["pair_details"]]}
                   for c in rep["claims_analysis"]],
    }
    out_dir = os.path.join(HERE, "journey")
    os.makedirs(out_dir, exist_ok=True)
    json.dump(t, open(os.path.join(out_dir, "trace.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", os.path.join(out_dir, "trace.json"))
    print("answer:", t["generation"]["answer"])
    print("decision:", rep["final_action"], rep["overall_status"])


if __name__ == "__main__":
    main()
