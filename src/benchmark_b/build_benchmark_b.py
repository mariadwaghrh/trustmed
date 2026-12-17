# D:\Trustmed\src\benchmark_b\build_benchmark_b.py
"""
Benchmark B (Section 3.5.2): from the written questions to the final question file.

Input:  data/benchmarks/benchmark_b/questions_draft.csv
        medicine, category, question, gold_answer, gold_phrase, answerable (yes/no), note
        gold_phrase is a short exact quote from the leaflet that contains the answer.
        list_start (optional) is the sentence that opens a long list ("Tell your doctor if you take ..."), when the
        gold phrase is one item far down that list. It is only shown to the reviewers; it is not a gold passage.

For every answerable question the script finds every chunk of that medicine's leaflet that contains the
gold phrase (overlapping chunks can both contain it), and records them as the gold passages with their
section, page and the leaflet's revision date. A phrase that is not found stops the script, so every gold
answer is tied to real leaflet text.

The questions are then split into development and test parts, 60:40, grouped by medicine so that no
leaflet is in both (as for Benchmark A, Section 3.12). Among many candidate splits the one closest to
60% in every category and answerability is kept, so the split is fixed and reproducible.

Output: data/benchmarks/benchmark_b/questions.csv

Usage:
  python src/benchmark_b/build_benchmark_b.py
"""
import csv
import os
import random
import re
import sys
from collections import Counter

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmark_a"))
from common import load_chunks  # noqa: E402

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DIR = os.path.join(BASE, "data", "benchmarks", "benchmark_b")
DEV_SHARE = 0.60
FIELDS = ["qid", "split", "medicine", "category", "question", "answerable", "gold_answer", "gold_chunk_ids",
          "gold_section", "gold_page", "revision_date", "gold_phrase", "writer", "reviewer", "note", "list_start"]


def norm(s):
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", s).strip().lower()


def choose_split(rows):
    meds = sorted({r["medicine"] for r in rows})
    target = Counter((r["category"], r["answerable"]) for r in rows)
    best = None
    for seed in range(500):
        rng = random.Random(seed)
        order = meds[:]
        rng.shuffle(order)
        dev, n = set(), 0
        for m in order:
            if n >= DEV_SHARE * len(rows):
                break
            dev.add(m)
            n += sum(r["medicine"] == m for r in rows)
        got = Counter((r["category"], r["answerable"]) for r in rows if r["medicine"] in dev)
        score = sum((got[k] - DEV_SHARE * v) ** 2 for k, v in target.items()) + 5 * (n - DEV_SHARE * len(rows)) ** 2
        if best is None or score < best[0]:
            best = (score, dev)
    return best[1]


def main():
    rows = list(csv.DictReader(open(os.path.join(DIR, "questions_draft.csv"), encoding="utf-8-sig")))
    chunks = load_chunks()
    missing = []
    for r in rows:
        if r["answerable"] != "yes":
            r.update(gold_chunk_ids="", gold_section="", gold_page="", revision_date="")
            continue
        phrase = norm(r["gold_phrase"])
        hits = [c for c in chunks if c["medicine"] == r["medicine"] and phrase in norm(c["content"])]
        if not hits:
            missing.append(f'{r["medicine"]}: "{r["gold_phrase"]}"')
            continue
        start = norm(r.get("list_start") or "")
        if start and not any(c["medicine"] == r["medicine"] and start in norm(c["content"]) for c in chunks):
            missing.append(f'{r["medicine"]}: "{r["list_start"]}"')
            continue
        r["gold_chunk_ids"] = "|".join(c["chunk_id"] for c in hits)
        r["gold_section"] = hits[0]["section"]
        r["gold_page"] = str(hits[0]["page"])
        r["revision_date"] = hits[0].get("revision_date") or ""
    if missing:
        raise SystemExit("⛔ gold phrase not found in the leaflet:\n  " + "\n  ".join(missing))

    dev = choose_split(rows)
    for i, r in enumerate(rows, 1):
        r["qid"] = f"B{i:03d}"
        r["split"] = "dev" if r["medicine"] in dev else "test"
        r.setdefault("writer", "")
        r["writer"] = r["writer"] or "AI draft (Dec 9), needs team review"
        r.setdefault("reviewer", "")
    out = os.path.join(DIR, "questions.csv")
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"📄 {out}: {len(rows)} questions")
    print("answerable:", dict(Counter(r["answerable"] for r in rows)))
    print("category:", dict(Counter(r["category"] for r in rows)))
    print("leaflets with answerable questions:", len({r["medicine"] for r in rows if r["answerable"] == "yes"}))
    for s in ("dev", "test"):
        part = [r for r in rows if r["split"] == s]
        print(f"{s}: {len(part)} questions, {len({r['medicine'] for r in part})} medicines, "
              f"answerable {sum(r['answerable'] == 'yes' for r in part)}, "
              f"by category {dict(Counter(r['category'][:5] for r in part))}")
    multi = [r["qid"] for r in rows if "|" in r["gold_chunk_ids"]]
    print(f"questions with more than one gold chunk (overlap or repeated text): {len(multi)}")


if __name__ == "__main__":
    main()
