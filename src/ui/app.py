# D:\Trustmed\src\ui\app.py
"""
TrustMed interface: a local web page on top of the same pipeline the benchmarks use
(retrieval.py -> generate.py -> guardrail.py). It adds no logic of its own to the decision.

  python src/ui/app.py                # opens http://127.0.0.1:8600 in the browser
  python src/ui/app.py --no-browser

Needs Ollama running and PostgreSQL in WSL, like the rest of the project.

What the page may show:
  - The draft answer is never sent to the page as an answer before the guardrail has finished.
  - If any claim is not supported, the page shows the fixed abstention message. The claims that were held back
    are in the details view only, marked as not released (Section 4.7.5 record).

Privacy (Section 1.9): the server listens on this computer only, and questions are not written to disk or to the log.
The Hugging Face libraries are put in offline mode, so they only read models that are already on this computer.
"""
import argparse
import csv
import json
import os
import queue
import re
import sys
import threading
import time
import webbrowser

# Before any model library is imported: use the saved models, never the internet
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")   # The Windows console (cp1252) cannot print emoji

import httpx  # noqa: E402
import uvicorn  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.middleware import Middleware  # noqa: E402
from starlette.middleware.trustedhost import TrustedHostMiddleware  # noqa: E402
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from starlette.routing import Mount, Route  # noqa: E402
from starlette.staticfiles import StaticFiles  # noqa: E402

from helpers.config import settings  # noqa: E402
from medicine_check import MedicineCheck  # noqa: E402
import leaflet_page  # noqa: E402

STATIC = os.path.join(HERE, "static")
CHUNKS = os.path.join(settings.PROCESSED_DIR, "trustmed_leaflets_chunks.json")
MANIFEST = os.path.join(settings.RAW_DATA_DIR, "manifest.csv")
MAX_QUESTION_CHARS = 500
# tau_e, tau_c and the temperature in config.py are the values chosen on the Benchmark A dev split (30/12/2026).
THRESHOLDS_PROVISIONAL = False


def load_leaflets() -> list[dict]:
    """The medicines in the corpus, from the files the pipeline itself uses."""
    with open(CHUNKS, encoding="utf-8") as f:
        files = {c["medicine"]: c["filename"] for c in json.load(f)}
    with open(MANIFEST, encoding="utf-8-sig", newline="") as f:
        rows = {r["filename"]: r for r in csv.DictReader(f)}
    return [{
        "medicine": med,
        "product": rows[fn]["medicine_name"],
        "class": rows[fn]["therapeutic_class"],
        "revision_date": rows[fn]["revision_date"],
        "pdf": f"/leaflets/{fn}",
        "filename": fn,
    } for med, fn in sorted(files.items())]


def load_page_ends() -> dict:
    """(file, first page, passage text) -> last page of the chunk, for the coloured leaflet page."""
    with open(CHUNKS, encoding="utf-8") as f:
        return {(c["filename"], int(c["page"]), " ".join(c["content"].split())): int(c["page_end"])
                for c in json.load(f)}


LEAFLETS = load_leaflets()
PAGE_END = load_page_ends()
MEDICINES = {x["medicine"]: x for x in LEAFLETS}
PDF_FILES = {x["filename"] for x in LEAFLETS}


class Pipeline:
    """Loads the models once, in the background, then answers one question at a time."""

    def __init__(self):
        self.ready = False
        self.error = None
        self.loading = "Starting"
        self.lock = threading.Lock()   # one CPU: two answers together would only slow each other down

    def load(self):
        try:
            self.loading = "Loading the search model"
            from retrieval import PostgresRetriever
            self.retriever = PostgresRetriever()
            self.loading = "Connecting to the language model"
            from generate import MedicalLLM
            self.generator = MedicalLLM()
            self.loading = "Loading the language model"
            self.warm_up()
            self.loading = "Loading the guardrail"
            from guardrail import NLIGuardrail
            self.guardrail = NLIGuardrail(tau_e=settings.TAU_E, tau_c=settings.TAU_C,
                                           temperature=settings.NLI_TEMPERATURE, aggregation=settings.NLI_AGGREGATION)
            self.loading = "Checking the database"
            self.retriever.retrieve("test", top_k=1)
            self.ready = True
            print("✅ Ready.")
            threading.Thread(target=self.keep_database_awake, daemon=True).start()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print(f"⛔ Could not start the pipeline: {self.error}")

    def warm_up(self):
        """Asks Ollama to put the model in memory now, so the first question is not slower than the others."""
        try:
            r = httpx.post(f"{self.generator.base_url}/api/generate", json={"model": settings.LLM_MODEL_NAME}, timeout=300)
        except httpx.TransportError as e:
            raise RuntimeError("Ollama is not running on this computer. Start it, then start TrustMed again.") from e
        if r.status_code != 200:
            raise RuntimeError(f"Ollama could not load {settings.LLM_MODEL_NAME}: {r.text[:200]}")

    def keep_database_awake(self):
        """retrieval.py keeps WSL (and PostgreSQL in it) awake for 5 minutes; without this, the first question
        after a pause waits about 20 seconds for the database to start again."""
        while True:
            time.sleep(240)
            try:
                self.retriever.wsl_ip = self.retriever._ensure_wsl_postgres()
            except OSError as e:
                print(f"   (could not keep WSL awake: {e})")

    def answer(self, question: str, medicine: str | None, emit):
        """Runs the three stages and reports each one through emit(event)."""
        if not self.lock.acquire(blocking=False):
            emit({"type": "stage", "stage": "waiting"})
            self.lock.acquire()
        try:
            t0 = time.perf_counter()
            emit({"type": "stage", "stage": "retrieval"})
            chunks = self.retriever.retrieve(question, medicine=medicine, top_k=settings.TOP_K)
            retrieval_sec = time.perf_counter() - t0

            emit({"type": "stage", "stage": "generation", "passages": len(chunks)})
            draft = self.generator.generate_with_stats(question, chunks)

            emit({"type": "stage", "stage": "guardrail"})
            report = self.guardrail.verify_answer(draft["answer"], chunks)
            emit({"type": "result", "result": build_result(
                question, medicine, draft, report, retrieval_sec, time.perf_counter() - t0)})
        finally:
            self.lock.release()


def words(text: str) -> list[tuple[str, int]]:
    """The words of a text in lower case, with the position where each one ends."""
    return [(m.group().lower(), m.end()) for m in re.finditer(r"\w+", text)]


def cite_answer(answer: str, claims: list[str]) -> list[dict]:
    """
    Cuts the released answer after each claim, so the page can put the citation there.
    Only the place of the citation is worked out here: the answer text is not changed.
    A claim that cannot be found word for word (its wording was cleaned) is added at the end.
    """
    ans = words(answer)
    segments, text_pos, word_pos, missing = [], 0, 0, []
    for i, claim in enumerate(claims):
        cw = [w for w, _ in words(claim)]
        hit = next((j for j in range(word_pos, len(ans) - len(cw) + 1)
                    if [w for w, _ in ans[j:j + len(cw)]] == cw), None) if cw else None
        if hit is None:
            missing.append(i)
            continue
        word_pos = hit + len(cw)
        end = ans[word_pos - 1][1]
        while end < len(answer) and answer[end] in ".!?,;)\"'%":
            end += 1
        segments.append({"text": answer[text_pos:end], "claims": [i]})
        text_pos = end
    if text_pos < len(answer) or missing:
        segments.append({"text": answer[text_pos:], "claims": missing})
    return segments


def build_result(question, medicine, draft, report, retrieval_sec, total_sec) -> dict:
    released = report["final_action"] == "RELEASE"
    released_text = pipeline.guardrail.released_text(draft["answer"]) if released else ""
    claims = []
    for c in report["claims_analysis"]:
        cit = c.get("citation") or {}
        leaflet = MEDICINES.get(cit.get("medicine"))
        claims.append({
            "claim": c["claim"],
            "hypothesis": c["hypothesis"],
            "status": c["status"],
            "E": c["E_score"], "C": c["C_score"], "N": c["N_score"],
            "passage_conflict": c["passage_conflict"],
            "medicine": cit.get("medicine"),
            "section": cit.get("section"),
            "page": cit.get("page"),
            "revision_date": cit.get("revision_date"),
            "passage": cit.get("supporting_passage"),
            "pdf": f"{leaflet['pdf']}#page={cit['page']}" if leaflet and cit.get("page") else None,
            "file": leaflet["filename"] if leaflet else None,
        })
    return {
        "question": question,
        "medicine": medicine,
        "released": released,
        "status": report["overall_status"],
        "message": None if released else settings.ABSTENTION_MESSAGE,
        "answer": cite_answer(released_text, [c["claim"] for c in claims]) if released else None,
        "claims": claims,
        "cut": draft["hit_length_cap"],
        "thresholds": {"tau_e": settings.TAU_E, "tau_c": settings.TAU_C, "temperature": settings.NLI_TEMPERATURE,
                       "provisional": THRESHOLDS_PROVISIONAL},
        "k": settings.TOP_K,
        "times": {"retrieval": round(retrieval_sec, 1), "generation": draft["total_sec"],
                  "guardrail": round(report["guardrail_latency_sec"], 1), "total": round(total_sec, 1)},
    }


pipeline = Pipeline()
medicine_check = MedicineCheck(MEDICINES)


def is_local_model() -> bool:
    return any(h in settings.OLLAMA_URL for h in ("://localhost", "://127.0.0.1", "://[::1]"))


async def status(request):
    return JSONResponse({"ready": pipeline.ready, "loading": pipeline.loading, "error": pipeline.error,
                         "offline": is_local_model()})


async def info(request):
    return JSONResponse({
        "leaflets": [{k: v for k, v in x.items() if k != "filename"} for x in LEAFLETS],
        "disclaimer": settings.DISCLAIMER,
        "max_chars": MAX_QUESTION_CHARS,
        "models": {"llm": settings.LLM_MODEL_NAME, "embedding": settings.EMBEDDING_MODEL_NAME.split("/")[-1],
                   "nli": settings.NLI_MODEL_NAME.split("/")[-1]},
    })


async def ask(request):
    try:
        body = await request.json()
        question = " ".join(str(body.get("question") or "").split())
        medicine = body.get("medicine") or None
        confirmed = body.get("confirmed") is True      # the user was asked which leaflet is meant
    except (ValueError, AttributeError):
        return JSONResponse({"error": "The request was not valid."}, status_code=400)
    if not question or len(question) > MAX_QUESTION_CHARS:
        return JSONResponse({"error": f"Write a question of up to {MAX_QUESTION_CHARS} characters."}, status_code=400)
    if medicine is not None and (not isinstance(medicine, str) or medicine not in MEDICINES):
        return JSONResponse({"error": "That medicine is not in the leaflet collection."}, status_code=400)
    if not pipeline.ready:
        return JSONResponse({"error": "TrustMed is still loading. Try again in a moment."}, status_code=503)

    events = queue.Queue()
    if not confirmed:
        found = medicine_check.check(question, medicine)
        if found["action"] == "ask":
            return Response(json.dumps({"type": "choose", "named": found["named"], "missing": found["missing"]}) + "\n",
                            media_type="application/x-ndjson")
        if found["medicine"] != medicine:
            medicine = found["medicine"]
            events.put({"type": "medicine", "medicine": medicine})

    def work():
        # In its own thread, so closing the page cannot leave the lock taken
        try:
            pipeline.answer(question, medicine, events.put)
        except Exception as e:
            print(f"⛔ {type(e).__name__} while answering a question.")   # not the question itself
            events.put({"type": "error", "error": str(e)})
        events.put(None)

    def stream():
        threading.Thread(target=work, daemon=True).start()
        while (event := events.get()) is not None:
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


async def leaflet_pdf(request):
    name = request.path_params["name"]
    if name not in PDF_FILES:
        return JSONResponse({"error": "No such leaflet."}, status_code=404)
    return FileResponse(os.path.join(settings.RAW_DATA_DIR, name), media_type="application/pdf",
                        content_disposition_type="inline", filename=name)


async def page_picture(request):
    """The cited leaflet page with the passage coloured (leaflet_page.py). Only passages of the corpus are drawn."""
    try:
        body = await request.json()
        name, page = body["file"], int(body["page"])
        passage = " ".join(str(body["passage"]).split())
        claim = str(body.get("claim") or "")[:1000]
    except (ValueError, KeyError, TypeError, AttributeError):
        return JSONResponse({"error": "The request was not valid."}, status_code=400)
    page_end = PAGE_END.get((name, page, passage))
    if name not in PDF_FILES or page_end is None:
        return JSONResponse({"error": "That passage is not in the leaflet collection."}, status_code=404)
    pages = leaflet_page.render(os.path.join(settings.RAW_DATA_DIR, name), page, page_end, passage, claim)
    return JSONResponse({"pages": pages})


async def home(request):
    return FileResponse(os.path.join(STATIC, "index.html"), headers={"Cache-Control": "no-cache"})


async def app_page(request):
    return FileResponse(os.path.join(STATIC, "app.html"), headers={"Cache-Control": "no-cache"})


class FreshStatic(StaticFiles):
    """The page files, checked again on every load, so a browser never mixes a new page with an old script."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


app = Starlette(
    routes=[
        Route("/", home),
        Route("/app", app_page),
        Route("/api/status", status),
        Route("/api/info", info),
        Route("/api/ask", ask, methods=["POST"]),
        Route("/leaflets/{name}", leaflet_pdf),
        Route("/api/page", page_picture, methods=["POST"]),
        Mount("/static", FreshStatic(directory=STATIC)),
    ],
    middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])],
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8600)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    threading.Thread(target=pipeline.load, daemon=True).start()
    url = f"http://127.0.0.1:{args.port}"
    print(f"🌐 TrustMed is at {url}  (the models take about a minute to load; Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
