# D:\Trustmed\src\audit\text_bounds.py
"""
Limits of the text that reaches the models, measured with the real tokenizers (audit item AUD-11).

  1. NLI input length. The cross-encoder reads [CLS] premise [SEP] hypothesis [SEP] and truncates above 512 tokens.
     The premise is a whole chunk after normalize_leaflet_chunk (which can repeat "Do not take X" in lists), the
     hypothesis is a claim after to_hypothesis. A claim is part of an answer, and an answer has at most 256 Llama
     tokens, so the worst case is the longest premise of the corpus with a whole answer as the hypothesis. Both are
     measured with the DeBERTa tokenizer, special tokens included, and the maxima seen in the saved runs are listed.
  2. Chunk limits: tokens per chunk with the all-MiniLM-L6-v2 tokenizer (the one used to cut them), and the chunk
     boundaries whose 40-token overlap holds no sentence end: there a sentence longer than the overlap is cut in
     both chunks and is not whole in either.
  3. The front-page warning boxes of gabapentin and tramadol, which are not indexed (error log E29): every sentence
     of each box is matched with the most similar sentence of the indexed chunks of the same leaflet.
Read-only; outputs in data/audit/text_bounds.json. Runs offline from the local model cache.

  python src/audit/text_bounds.py
"""
import glob
import json
import os
import re
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from transformers import AutoTokenizer  # noqa: E402

from guardrail import ClaimDecomposer, normalize_leaflet_chunk  # noqa: E402
from helpers.config import settings  # noqa: E402

DATA = os.path.join(ROOT, "data")
OVERLAP = 40
SENT_END = re.compile(r"[.!?;:](\s|$)|\s[-•]\s")


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


STOP = set("this that these medicine medicines contains contain which the a an and or if you your it its is are to of "
           "can may be will with for in on at as by not do does".split())


def words(t):
    """The content words of a text (common words left out, so that two wordings of one warning can be compared)."""
    return set(re.findall(r"[a-z0-9]+", t.lower())) - STOP


def main():
    chunks = json.load(open(os.path.join(DATA, "medical", "processed", "trustmed_leaflets_chunks.json"), encoding="utf-8"))
    nli = AutoTokenizer.from_pretrained(settings.NLI_MODEL_NAME)
    emb = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    dec = ClaimDecomposer()

    # ---- 1. NLI input length ----
    premise_len = [len(nli(normalize_leaflet_chunk(c["content"], c["medicine"]))["input_ids"]) for c in chunks]
    answers = []
    for path in glob.glob(os.path.join(DATA, "benchmarks", "benchmark_b", "results", "answers_*.jsonl")) + \
            glob.glob(os.path.join(DATA, "benchmarks", "benchmark_b", "natural_set", "answers_*.jsonl")):
        answers += [a["answer"] for a in jsonl(path) if a.get("answer")]
    hyp_len = sorted((len(nli(dec.to_hypothesis(a))["input_ids"]), a[:80]) for a in answers)
    pair_bound = max(premise_len) + hyp_len[-1][0] - 1          # each part counted with [CLS]/[SEP]: one is shared
    observed = {}
    import csv
    with open(os.path.join(DATA, "benchmarks", "benchmark_a", "results", "scores_cross-encoder-nli-deberta-v3-base.csv"),
              encoding="utf-8-sig") as f:
        a_rows = list(csv.DictReader(f))
    observed["benchmark_a_pairs"] = {"max": max(int(r["pair_tokens"]) for r in a_rows),
                                     "truncated": sum(r["truncated"] not in ("", "False", "0") for r in a_rows)}
    b = jsonl(os.path.join(DATA, "benchmarks", "benchmark_b", "results", "guard_scores.jsonl"))
    observed["benchmark_b_claims_all_passages"] = max(c["max_tokens"] for r in b for c in r["claims"])
    observed["benchmark_c_claims"] = max(r["max_tokens"] for r in jsonl(os.path.join(DATA, "benchmarks", "benchmark_c", "results", "scores.jsonl")))
    nat = os.path.join(DATA, "benchmarks", "benchmark_b", "natural_set", "results", "scores.jsonl")
    if os.path.exists(nat):
        observed["natural_set_claims"] = max(r["max_tokens"] for r in jsonl(nat))

    # the "joined passages" variant of Table 5.19 (development only) puts all five passages into one premise
    joined = []
    for r in jsonl(os.path.join(DATA, "benchmarks", "benchmark_b", "results", "answers_unguarded.jsonl")):
        if r.get("passages"):
            text = " ".join(normalize_leaflet_chunk(c["content"], c["medicine"]) for c in r["passages"][:settings.TOP_K])
            joined.append(len(nli(text)["input_ids"]))
    joined.sort()
    joined_premise = {"answers": len(joined), "min": joined[0], "median": joined[len(joined) // 2], "max": joined[-1],
                      "over_512": sum(n > 512 for n in joined),
                      "note": "longer than 512 tokens means the end of the joined passages is cut off before scoring"}

    # ---- 2. chunk limits and boundaries ----
    emb_len = [len(emb(c["content"], add_special_tokens=False)["input_ids"]) for c in chunks]
    cut_both, boundaries = [], 0
    for prev, nxt in zip(chunks, chunks[1:]):
        if (prev["filename"], prev["section"]) != (nxt["filename"], nxt["section"]):
            continue
        boundaries += 1
        ids = emb(prev["content"], add_special_tokens=False)["input_ids"]
        tail = emb.decode(ids[-OVERLAP:])                    # the part of prev that nxt repeats
        if not SENT_END.search(tail):
            cut_both.append({"leaflet": prev["medicine"], "section": prev["section"], "overlap_text": tail[:160]})

    # ---- 3. the front-page boxes that are not indexed ----
    unassigned = {u["filename"]: u["unassigned_text"] for u in json.load(open(os.path.join(DATA, "medical", "processed", "unassigned_text.json"), encoding="utf-8"))}
    boxes = {}
    for fn, start, stop in (("gabapentin.pdf", "This medicine contains gabapentin", "Read all of this leaflet"),
                            ("tramadol.pdf", "This medicine contains tramadol", "Read all of this leaflet")):
        text = unassigned[fn]
        box = text[text.index(start):text.index(stop)]
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", box) if s.strip()]
        leaflet_sents = [(c["section"], s.strip()) for c in chunks if c["filename"] == fn
                         for s in re.split(r"(?<=[.!?])\s+", c["content"]) if len(s.split()) > 3]
        found = []
        for s in sents:
            w = words(s)
            # the sentence of the leaflet that holds the most words of the box sentence (shorter one on a tie)
            sec, best = max(leaflet_sents, key=lambda x: (len(w & words(x[1])) / len(w), -len(x[1])))
            found.append({"box_sentence": s, "best_match_section": sec, "best_match": best,
                          "words_of_box_sentence_found": round(len(w & words(best)) / len(w), 2)})
        boxes[fn] = found

    out = {
        "nli_input": {
            "tokenizer": settings.NLI_MODEL_NAME, "limit": 512,
            "longest_premise_tokens": max(premise_len),
            "longest_whole_answer_as_hypothesis_tokens": hyp_len[-1][0], "answers_measured": len(answers),
            "worst_case_pair_tokens": pair_bound, "worst_case_fits": pair_bound <= 512,
            "observed_maxima": observed,
            "joined_five_passages_premise": joined_premise,
        },
        "chunks": {"tokenizer": "sentence-transformers/all-MiniLM-L6-v2", "n": len(chunks), "target": 200,
                   "overlap": OVERLAP, "min": min(emb_len), "max": max(emb_len),
                   "stored_token_count_max": max(c["token_count"] for c in chunks),
                   "boundaries_inside_a_section": boundaries,
                   "boundaries_without_a_sentence_end_in_the_overlap": len(cut_both),
                   "examples": cut_both[:8]},
        "front_page_boxes": boxes,
    }
    os.makedirs(os.path.join(DATA, "audit"), exist_ok=True)
    json.dump(out, open(os.path.join(DATA, "audit", "text_bounds.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "front_page_boxes"}, indent=1, ensure_ascii=False)[:3000])
    for fn, rows in boxes.items():
        for r in rows:
            print(fn, r["best_match_section"], r["words_of_box_sentence_found"], "|", r["box_sentence"][:70], "->", r["best_match"][:70])


if __name__ == "__main__":
    main()
