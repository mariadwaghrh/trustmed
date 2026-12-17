# D:\Trustmed\src\benchmark_b\run_benchmark_b.py
"""
Benchmark B run (Sections 3.6, 3.8, 3.11, 3.12): choose the retrieval settings on the dev questions, then
generate the unguarded answers to all 100 questions.

THE RULES, written on 2026-12-12 before any Benchmark B result was seen (Section 3.12). They are applied in
this order, on the answerable DEV questions only, and no decision is reopened after a later one is made.
Retrieval always searches all leaflets: the medicine name is not used as a filter.

  Decision 1, index (Section 3.6): exact search or HNSW with ef_search in {40, 80, 160}.
      Exact search is chosen if its median retrieval time per question (embedding the question + connecting
      + searching) is at most 1.0 second on this computer. If it is slower, the smallest ef_search whose
      Recall@8 equals exact search is chosen (160 if none does). Measured with the "original" embedding.
  Decision 2, embedding text: "original" (the chunk) or "titled" (medicine and section title on top).
      "titled" is chosen only if its MRR@8 is higher than that of "original" by more than 0.01.
  Decision 3, number of passages k in {1, 3, 5, 8} (Section 3.8):
      the smallest k whose Recall@k is within 2 percentage points of the highest Recall@k.

  For decisions 2 and 3 the same rule is repeated five times, each time leaving out one fifth of the dev
  medicines. The five choices and the scores on the left-out part are reported to show how stable the choice
  is; the choice itself is the one made on all the dev questions.

  Recall@k here = share of questions with at least one gold chunk in the first k (overlapping chunks can both
  hold the answer, so one is enough). MRR@8 = mean of 1/rank of the first gold chunk, 0 if not in the first 8.

Not decided here: tau_e and tau_c come from Benchmark A. The guardrail is applied later to the saved answers
and passages, so every configuration of Section 3.11 is judged on the same generated text.

Steps:
  python src/benchmark_b/run_benchmark_b.py decide            # dev only, a few minutes -> decisions.json
  python src/benchmark_b/run_benchmark_b.py generate          # all 100 answers, can be resumed (k = 3: about 1.5 hours, k = 8: about 3)
  python src/benchmark_b/run_benchmark_b.py generate --k 5    # dev only: another k, for the Section 3.8 table
  python src/benchmark_b/run_benchmark_b.py status            # how many answers are saved

  --trial (before the step name) uses the 20 old pilot questions and a separate folder, to check that the
  script works without looking at Benchmark B.

Protections:
  - every question must have two reviewers in questions.csv (Section 3.5.2) before the real run;
  - decisions.json is made once: repeating it needs --rerun-reason, which is saved in the file;
  - the real run accepts only the local Ollama (Section 3.14);
  - each answer carries the fingerprint of the questions, chunks, prompt, model and settings, and answers
    with different fingerprints are never mixed in one file.

Output: data/benchmarks/benchmark_b/results/
  retrieval_dev.csv, decisions.json, answers_unguarded.jsonl (or answers_dev_k<k>.jsonl)
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import random
import statistics
import sys
import time
from importlib.metadata import version

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path[:0] = [SRC, os.path.join(SRC, "benchmark_a")]
from common import CHUNKS_PATH, load_chunks, read_csv, write_csv  # noqa: E402
from helpers.config import settings  # noqa: E402

BENCH = os.path.join(settings.BASE_DIR, "data", "benchmarks")
QUESTIONS = os.path.join(BENCH, "benchmark_b", "questions.csv")
PILOT = os.path.join(BENCH, "retrieval_pilot_questions.csv")

K_VALUES = [1, 3, 5, 8]
DEPTH = max(K_VALUES)
INDEXES = {"exact": {"exact": True}, "hnsw_ef40": {"ef_search": 40},
           "hnsw_ef80": {"ef_search": 80}, "hnsw_ef160": {"ef_search": 160}}
MAX_EXACT_SEC = 1.0
MRR_MARGIN = 0.01
RECALL_MARGIN = 0.02
N_FOLDS = 5
SEED = 42

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------- input
def squash(text):
    """Lower case without spaces, so line breaks in the PDF text do not matter (as in retrieval_check.py)."""
    return "".join(text.lower().replace("\u2019", "'").replace("\u2018", "'").split())


def load_questions(trial, chunks):
    if not trial:
        rows = read_csv(QUESTIONS)
        for r in rows:
            r["gold"] = [g for g in r["gold_chunk_ids"].split("|") if g]
        known = {c["chunk_id"] for c in chunks}
        lost = [r["qid"] for r in rows if set(r["gold"]) - known or (r["answerable"] == "yes" and not r["gold"])]
        if lost:
            raise SystemExit(f"⛔ gold chunks missing from the chunk file for {lost}. Run build_benchmark_b.py again.")
        return rows
    rows = []
    for r in read_csv(PILOT):
        phrases = [squash(p) for p in r["gold_phrases"].split("|") if p.strip()]
        gold = [c["chunk_id"] for c in chunks
                if c["medicine"] == r["medicine"] and any(p in squash(c["content"]) for p in phrases)]
        rows.append({"qid": r["qid"], "split": "dev", "medicine": r["medicine"], "category": "",
                     "question": r["question"], "answerable": "yes" if gold else "no", "gold": gold})
    return rows


def check_reviewed(rows):
    left = [r["qid"] for r in rows if len({n.strip().lower() for n in r["reviewer"].split(",") if n.strip()}) < 2]
    if left:
        raise SystemExit(f"⛔ {len(left)} of {len(rows)} questions do not have two reviewers yet (Section 3.5.2), "
                         f"first: {left[:5]}.\n   Write the two names in the reviewer column of questions.csv, like "
                         f"\"maria, leen\". To check the script itself, use --trial.")


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------------------------------------------------------------- retrieval
class Search:
    """The project's retriever, with the database rows turned back into chunk ids."""

    def __init__(self, chunks):
        from retrieval import PostgresRetriever
        self.retriever = PostgresRetriever()
        self.ids = {(c["medicine"], c["content"]): c["chunk_id"] for c in chunks}
        self._check_database(len(chunks))
        self.retriever.retrieve("warm up", top_k=1)   # the first query is slower: not timed

    def _check_database(self, expected):
        conn = self.retriever._connect()
        cur = conn.cursor()
        cur.execute(f"SELECT medicine, content FROM {settings.TABLE_NAME};")
        stored = {(m, c) for m, c in cur.fetchall()}
        conn.close()
        if stored != set(self.ids):
            raise SystemExit(f"⛔ the database and the chunk file differ ({len(stored)} and {expected} chunks, "
                             f"{len(stored & set(self.ids))} in both). Run src/populate_postgres.py first.")

    def top(self, question, variant, index):
        t0 = time.perf_counter()
        found = self.retriever.retrieve(question, top_k=DEPTH, variant=variant, **INDEXES[index])
        sec = time.perf_counter() - t0
        for c in found:
            c["chunk_id"] = self.ids[(c["medicine"], c["content"])]
        return found, sec


def rank_of_gold(chunk_ids, gold):
    return next((i for i, c in enumerate(chunk_ids, 1) if c in gold), 0)


def recall_at(ranks, k):
    return sum(0 < r <= k for r in ranks) / len(ranks)


def mrr(ranks):
    return sum(1 / r for r in ranks if r) / len(ranks)


# ---------------------------------------------------------------- the rules
def choose_index(median_sec, ranks):
    if median_sec["exact"] <= MAX_EXACT_SEC:
        return "exact"
    goal = recall_at(ranks["exact"], DEPTH)
    return next((i for i in ("hnsw_ef40", "hnsw_ef80", "hnsw_ef160") if recall_at(ranks[i], DEPTH) == goal),
                "hnsw_ef160")


def choose_variant(ranks):
    return "titled" if mrr(ranks["titled"]) - mrr(ranks["original"]) > MRR_MARGIN + 1e-9 else "original"


def choose_k(ranks):
    best = max(recall_at(ranks, k) for k in K_VALUES)
    return next(k for k in K_VALUES if recall_at(ranks, k) >= best - RECALL_MARGIN - 1e-9)


def medicine_folds(medicines):
    """Fold number per medicine, so that all questions about a medicine are in the same fold."""
    order = sorted(set(medicines))
    random.Random(SEED).shuffle(order)
    return {m: i % N_FOLDS for i, m in enumerate(order)}


# ---------------------------------------------------------------- step 1: decide
def decide(args, rows, chunks, out_dir):
    path = os.path.join(out_dir, "decisions.json")
    history = []
    if os.path.exists(path):
        if not args.rerun_reason:
            raise SystemExit("⛔ decisions.json already exists, and decisions are made once (Section 3.12). If there "
                             "is a real reason (a bug, not a result you dislike), add --rerun-reason \"...\".")
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
        history = old["history"] + [{"made": old["made"], "chosen": old["chosen"],
                                     "replaced_because": args.rerun_reason}]

    dev = [r for r in rows if r["split"] == "dev" and r["answerable"] == "yes"]
    print(f"🔎 {len(dev)} answerable dev questions, {len({r['medicine'] for r in dev})} medicines")
    search = Search(chunks)

    ranks, seconds, table = {}, {}, []
    for variant in ("original", "titled"):
        for index in INDEXES:
            key = (variant, index)
            ranks[key], seconds[key] = [], []
            for r in dev:
                found, sec = search.top(r["question"], variant, index)
                ids = [c["chunk_id"] for c in found]
                rank = rank_of_gold(ids, r["gold"])
                ranks[key].append(rank)
                seconds[key].append(sec)
                table.append({"qid": r["qid"], "medicine": r["medicine"], "variant": variant, "index": index,
                              "gold_rank": rank, "seconds": round(sec, 4), "gold": "|".join(r["gold"]),
                              "retrieved": "|".join(ids)})

    def scores(rk):
        return {**{f"recall@{k}": round(recall_at(rk, k), 4) for k in K_VALUES}, "mrr@8": round(mrr(rk), 4)}

    results = {f"{v} / {i}": {**scores(ranks[v, i]), "median_sec": round(statistics.median(seconds[v, i]), 4)}
               for v, i in ranks}
    index = choose_index({i: statistics.median(seconds["original", i]) for i in INDEXES},
                         {i: ranks["original", i] for i in INDEXES})
    by_variant = {v: ranks[v, index] for v in ("original", "titled")}
    variant = choose_variant(by_variant)
    k = choose_k(by_variant[variant])

    fold_of = medicine_folds(r["medicine"] for r in dev)
    folds = []
    for f in range(N_FOLDS):
        inside = [n for n, r in enumerate(dev) if fold_of[r["medicine"]] != f]
        held = [n for n, r in enumerate(dev) if fold_of[r["medicine"]] == f]
        v = choose_variant({name: [rk[n] for n in inside] for name, rk in by_variant.items()})
        # k is judged with the variant chosen on all dev questions: decision 2 is already closed
        fk = choose_k([by_variant[variant][n] for n in inside])
        held_v, held_k = [by_variant[v][n] for n in held], [by_variant[variant][n] for n in held]
        folds.append({"fold": f + 1, "held_out_questions": len(held), "variant": v,
                      "held_out_mrr@8": round(mrr(held_v), 4), "k": fk,
                      "held_out_recall@k": round(recall_at(held_k, fk), 4)})

    record = {
        "made": datetime.datetime.now().isoformat(timespec="seconds"),
        "trial": args.trial,
        "chosen": {"index": index, "variant": variant, "k": k},
        "rules": {"max_exact_sec": MAX_EXACT_SEC, "mrr_margin": MRR_MARGIN, "recall_margin": RECALL_MARGIN},
        "dev_questions": len(dev),
        "results": results,
        "five_fold": folds,
        "questions_sha256": file_sha(PILOT if args.trial else QUESTIONS),
        "chunks_sha256": file_sha(CHUNKS_PATH),
        "history": history,
    }
    write_csv(os.path.join(out_dir, "retrieval_dev.csv"), table, list(table[0]))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    print(f"\n{'search':24s}" + "".join(f"{'R@' + str(x):>8s}" for x in K_VALUES) + f"{'MRR@8':>8s}{'median s':>10s}")
    for name, s in results.items():
        print(f"{name:24s}" + "".join(f"{s[f'recall@{x}']:8.3f}" for x in K_VALUES)
              + f"{s['mrr@8']:8.3f}{s['median_sec']:10.3f}")
    print(f"\n✅ chosen: index = {index}, embedding = {variant}, k = {k}")
    print("   five folds: embedding " + ", ".join(x["variant"] for x in folds)
          + " | k " + ", ".join(str(x["k"]) for x in folds))
    print(f"📄 {path}")


# ---------------------------------------------------------------- step 2: generate
def ollama_digest(base_url):
    import httpx
    models = httpx.get(f"{base_url}/api/tags", timeout=10).json()["models"]
    digest = next((m["digest"] for m in models if m["name"] == settings.LLM_MODEL_NAME), None)
    if digest is None:
        raise SystemExit(f"⛔ Ollama does not have {settings.LLM_MODEL_NAME}. Run: ollama pull {settings.LLM_MODEL_NAME}")
    return digest


def read_answers(path):
    """Saved answers by question. A last line cut off by a crash is removed, so that question runs again."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    done = {}
    for n, line in enumerate(lines):
        try:
            a = json.loads(line)
        except json.JSONDecodeError:
            if n != len(lines) - 1:
                raise SystemExit(f"⛔ line {n + 1} of {path} is damaged.")
            with open(path, "w", encoding="utf-8") as f:
                f.writelines(x + "\n" for x in lines[:-1])
            break
        done[a["qid"]] = a
    return done


def answers_path(out_dir, k=None):
    return os.path.join(out_dir, f"answers_dev_k{k}.jsonl" if k else "answers_unguarded.jsonl")


def generate(args, rows, chunks, out_dir):
    decisions = os.path.join(out_dir, "decisions.json")
    if not os.path.exists(decisions):
        raise SystemExit("⛔ no decisions.json yet: run the decide step first.")
    with open(decisions, encoding="utf-8") as f:
        d = json.load(f)
    if (d["questions_sha256"], d["chunks_sha256"]) != (file_sha(PILOT if args.trial else QUESTIONS),
                                                       file_sha(CHUNKS_PATH)):
        raise SystemExit("⛔ the questions or the chunks changed after the decisions were made. Run decide again "
                         "with --rerun-reason.")
    chosen = d["chosen"]
    other_k = args.k if args.k and args.k != chosen["k"] else None
    k = other_k or chosen["k"]
    if other_k:
        rows = [r for r in rows if r["split"] == "dev"]   # other values of k are never run on the test questions

    from generate import MAX_ANSWER_TOKENS, SYSTEM_PROMPT, MedicalLLM
    llm = MedicalLLM()
    if not llm.is_local and not args.trial:
        raise SystemExit("⛔ the real run uses the local Ollama only (Section 3.14). Unset TRUSTMED_OLLAMA_URL.")
    setup = {
        "index": chosen["index"], "variant": chosen["variant"], "k": k,
        "model": settings.LLM_MODEL_NAME, "model_digest": ollama_digest(llm.base_url),
        "temperature": 0.0, "seed": 42, "max_answer_tokens": MAX_ANSWER_TOKENS,
        "prompt": SYSTEM_PROMPT + "\n---\n" + llm.prompt_template.messages[1].prompt.template,
        "embedding_model": settings.EMBEDDING_MODEL_NAME,
        "questions_sha256": d["questions_sha256"], "chunks_sha256": d["chunks_sha256"],
        "ollama": "local" if llm.is_local else "remote",
    }
    fingerprint = hashlib.sha256(json.dumps(setup, sort_keys=True).encode()).hexdigest()[:16]

    path = answers_path(out_dir, other_k)
    done = read_answers(path)
    if any(a["fingerprint"] != fingerprint for a in done.values()):
        raise SystemExit(f"⛔ {path} was made with other settings. Rename the old file to keep it, then run again.")
    with open(path.replace(".jsonl", "_setup.json"), "w", encoding="utf-8") as f:
        json.dump({"fingerprint": fingerprint, **setup, "python": platform.python_version(),
                   "system": platform.platform(), "processor": platform.processor(),
                   "packages": {p: version(p) for p in ("langchain-ollama", "sentence-transformers", "transformers",
                                                        "torch", "psycopg2-binary")}}, f, ensure_ascii=False, indent=2)

    todo = [r for r in rows if r["qid"] not in done][:args.limit]
    print(f"📋 {len(done)} answers saved, {len(todo)} to do now (k = {k}, {chosen['variant']}, {chosen['index']})")
    if not todo:
        return
    search = Search(chunks)
    started = time.perf_counter()
    for n, r in enumerate(todo, 1):
        found, search_sec = search.top(r["question"], chosen["variant"], chosen["index"])
        passages = found[:k]
        stats = llm.generate_with_stats(r["question"], passages)
        line = {
            "qid": r["qid"], "split": r["split"], "medicine": r["medicine"], "category": r["category"],
            "answerable": r["answerable"], "question": r["question"], "gold_chunk_ids": r["gold"],
            "answer": stats.pop("answer"), "retrieval_sec": round(search_sec, 3), **stats,
            "retrieved_top8": [c["chunk_id"] for c in found],
            "passages": [{x: c[x] for x in ("chunk_id", "medicine", "section", "page", "revision_date",
                                            "similarity", "content")} for c in passages],
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"), "fingerprint": fingerprint,
        }
        with open(path, "a", encoding="utf-8") as f:   # saved one by one, so a stop loses at most one answer
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        left = (time.perf_counter() - started) / n * (len(todo) - n) / 60
        print(f"   {n}/{len(todo)} {r['qid']} {stats['total_sec']}s, about {left:.0f} min left", flush=True)
    print(f"📄 {path}")


def status(args, rows, chunks, out_dir):
    has = os.path.exists(os.path.join(out_dir, "decisions.json"))
    print(f"decisions: {'made' if has else 'not made yet'}")
    print(f"answers_unguarded: {len(read_answers(answers_path(out_dir)))}/{len(rows)}")
    dev = sum(r["split"] == "dev" for r in rows)
    for k in K_VALUES:
        if os.path.exists(answers_path(out_dir, k)):
            print(f"answers_dev_k{k}: {len(read_answers(answers_path(out_dir, k)))}/{dev}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial", action="store_true", help="use the 20 pilot questions, not Benchmark B")
    steps = ap.add_subparsers(dest="step", required=True)
    p = steps.add_parser("decide", help="choose index, embedding and k on the dev questions")
    p.add_argument("--rerun-reason", default=None, help="needed if the decisions were already made")
    p = steps.add_parser("generate", help="write the unguarded answers")
    p.add_argument("--k", type=int, choices=K_VALUES, default=None, help="another k, on the dev questions only")
    p.add_argument("--limit", type=int, default=None, help="stop after this many new answers")
    steps.add_parser("status", help="how far the run is")
    args = ap.parse_args()

    out_dir = os.path.join(BENCH, "benchmark_b", "results_trial" if args.trial else "results")
    chunks = load_chunks()
    rows = load_questions(args.trial, chunks)
    if not args.trial and args.step != "status":
        check_reviewed(rows)
    if args.step != "status":
        os.makedirs(out_dir, exist_ok=True)
    {"decide": decide, "generate": generate, "status": status}[args.step](args, rows, chunks, out_dir)


if __name__ == "__main__":
    main()
