# D:\Trustmed\src\audit\release_manifest.py
"""
A record of exactly what the reported results were made with (audit item AUD-13).

It writes data/audit/release_manifest.json and data/audit/requirements_lock.txt:
  - the code version (git commit, and whether files were changed since),
  - the Python packages of the environment (pip freeze), Python, PostgreSQL and pgvector versions,
  - the exact models: the Ollama digest of the generator, the Hugging Face snapshot of the NLI and embedding models
    and the spaCy model version, checked against the digest saved with the Benchmark B answers,
  - the corpus: each leaflet PDF checked against the SHA-256 in data/medical/raw/manifest.csv (with its source URL
    and download date), and the SHA-256 of the chunk file,
  - the SHA-256 of every frozen split, label, score, answer and result file used in Chapter Five.
Nothing is changed. The database password is read by the project's own code and is never printed or saved.

  python src/audit/release_manifest.py
"""
import csv
import glob
import hashlib
import json
import os
import platform
import subprocess
import sys

os.environ["HF_HUB_OFFLINE"] = "1"          # the models are read from the local cache only
os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "data", "audit")
HF = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
FROZEN = [
    "data/benchmarks/benchmark_a/benchmark_a_final.csv", "data/benchmarks/benchmark_a/benchmark_a_split.csv",
    "data/benchmarks/benchmark_a/results/scores_cross-encoder-nli-deberta-v3-base.csv",
    "data/benchmarks/benchmark_a/results/scores_cross-encoder-nli-deberta-v3-small.csv",
    "data/benchmarks/benchmark_a/results/selection.json", "data/benchmarks/benchmark_a/results/final_test.json",
    "data/benchmarks/benchmark_b/questions.csv", "data/benchmarks/benchmark_b/results/answers_unguarded.jsonl",
    "data/benchmarks/benchmark_b/results/answers_unguarded_setup.json", "data/benchmarks/benchmark_b/results/guard_scores.jsonl",
    "data/benchmarks/benchmark_b/results/guard_choice.json", "data/benchmarks/benchmark_b/results/guard_test.json",
    "data/benchmarks/benchmark_b/results/citations.json", "data/benchmarks/benchmark_b/labels/claim_labels.csv",
    "data/benchmarks/benchmark_b/labels/claim_gold.csv", "data/benchmarks/benchmark_b/labels/claims.csv",
    "data/benchmarks/benchmark_b/natural_set/results/result.json", "data/benchmarks/benchmark_b/natural_set/labels/claim_gold.csv",
    "data/benchmarks/benchmark_c/benchmark_c.csv", "data/benchmarks/benchmark_c/labels/pool_gold.csv",
    "data/benchmarks/benchmark_c/labels/pool_labels.csv", "data/benchmarks/benchmark_c/results/scores.jsonl",
    "data/benchmarks/benchmark_c/results/result.json", "data/medical/processed/trustmed_leaflets_chunks.json",
]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def hf_snapshot(repo):
    ref = os.path.join(HF, "models--" + repo.replace("/", "--"), "refs", "main")
    return open(ref).read().strip() if os.path.exists(ref) else None


def main():
    from helpers.config import settings
    os.makedirs(OUT, exist_ok=True)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    open(os.path.join(OUT, "requirements_lock.txt"), "w", encoding="utf-8").write(
        f"# pip freeze of the environment that ran the experiments ({platform.python_version()})\n" + freeze)
    import httpx
    tags = httpx.get(f"{settings.OLLAMA_URL}/api/tags", timeout=10).json()["models"]
    llm = next(m for m in tags if m["name"] == settings.LLM_MODEL_NAME)
    # the Ollama version matters too: a new version can word an answer differently (Section 5.12)
    ollama_version = httpx.get(f"{settings.OLLAMA_URL}/api/version", timeout=10).json().get("version")
    setup = json.load(open(os.path.join(ROOT, "data", "benchmarks", "benchmark_b", "results", "answers_unguarded_setup.json"), encoding="utf-8"))
    saved_digest = next((v for k, v in setup.items() if "digest" in k.lower()), None)
    import spacy
    db = {}
    try:
        from retrieval import PostgresRetriever
        conn = PostgresRetriever.__new__(PostgresRetriever)
        conn.wsl_ip = conn._ensure_wsl_postgres()
        c = conn._connect()
        cur = c.cursor()
        cur.execute("SELECT version();")
        db["postgresql"] = cur.fetchone()[0].split(",")[0]
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
        db["pgvector"] = cur.fetchone()[0]
        cur.execute(f"SELECT COUNT(*) FROM {settings.TABLE_NAME};")
        db["chunks_in_table"] = cur.fetchone()[0]
        c.close()
    except Exception as e:  # the record still says what could not be read
        db["error"] = type(e).__name__
    leaflets = []
    with open(os.path.join(ROOT, "data", "medical", "raw", "manifest.csv"), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            got = sha(os.path.join(ROOT, "data", "medical", "raw", r["filename"]))
            leaflets.append({"file": r["filename"], "source_url": r["source_url"], "download_date": r["download_date"],
                             "revision_date": r["revision_date"], "sha256": got, "matches_manifest": got == r["sha256"]})
    import torch
    import transformers
    import sentence_transformers
    out = {
        "code": {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                 "changed_files_since_commit": [l[3:] for l in subprocess.run(  # not git(): strip() would cut the first line
                     ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
                     if l.strip()]},
        "environment": {"python": platform.python_version(), "os": platform.platform(), "torch": torch.__version__,
                        "transformers": transformers.__version__, "sentence_transformers": sentence_transformers.__version__,
                        "spacy": spacy.__version__, "pip_freeze_file": "data/audit/requirements_lock.txt", **db},
        "models": {
            "generator": {"name": settings.LLM_MODEL_NAME, "ollama_version": ollama_version,
                          "ollama_digest": llm.get("digest"), "size_bytes": llm.get("size"),
                          "quantization": llm.get("details", {}).get("quantization_level"),
                          "digest_saved_with_benchmark_b_answers": saved_digest,
                          "same_as_benchmark_b": bool(saved_digest) and str(llm.get("digest", "")).startswith(str(saved_digest)[:12])},
            "nli": {"name": settings.NLI_MODEL_NAME, "hf_snapshot": hf_snapshot(settings.NLI_MODEL_NAME),
                    "temperature": settings.NLI_TEMPERATURE, "tau_e": settings.TAU_E, "tau_c": settings.TAU_C,
                    "aggregation": settings.NLI_AGGREGATION},
            "embedding": {"name": "sentence-transformers/all-MiniLM-L6-v2",
                          "hf_snapshot": hf_snapshot("sentence-transformers/all-MiniLM-L6-v2")},
            "spacy": {"name": "en_core_web_sm", "version": spacy.load("en_core_web_sm").meta["version"]},
        },
        "corpus": {"leaflets": len(leaflets), "all_match_manifest": all(l["matches_manifest"] for l in leaflets),
                   "files": leaflets},
        "frozen_files": {p: sha(os.path.join(ROOT, p)) for p in FROZEN if os.path.exists(os.path.join(ROOT, p))},
    }
    json.dump(out, open(os.path.join(OUT, "release_manifest.json"), "w", encoding="utf-8"), indent=2)
    print(json.dumps({k: out[k] for k in ("code", "environment", "models")}, indent=1))
    print(f"leaflets matching the manifest: {sum(l['matches_manifest'] for l in leaflets)}/{len(leaflets)}; "
          f"frozen files hashed: {len(out['frozen_files'])}")


if __name__ == "__main__":
    main()
