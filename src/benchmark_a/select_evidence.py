# D:\Trustmed\src\benchmark_a\select_evidence.py
"""
Step 1 — choosing the evidence passages and building the drafting sheet.

For each clinical category (Table 3.3) it picks candidate sentences from the leaflets, taking turns between them (round-robin)
so that no leaflet dominates, and takes more than needed (--oversample) so the students can drop the weak ones.

Output: drafting_sheet.csv. The students fill in:
  claim               a sentence that makes sense on its own, directly supported by the evidence (supported)
  insufficient_claim  (optional) a sentence about the same medicine that the passage does not settle: neither supports nor contradicts
  insufficient_type   wrong_attribute | missing_detail | off_label | absent_from_evidence | unestablished_qualifier
  writer              name of the writer
  use                 y or n

Usage:
  python src/benchmark_a/select_evidence.py
  python src/benchmark_a/select_evidence.py --add-missing   # append rows for leaflets not in the sheet yet
"""
import argparse
import math
import os
import random
import re
from collections import defaultdict

from common import (QUOTAS, SEED, bench_dir_arg, categorize, load_chunks,
                    split_sentences, write_csv)

FIELDS = [
    "draft_id", "category", "medicine", "chunk_id", "section", "page",
    "candidate_sentence", "evidence",
    "claim", "insufficient_claim", "insufficient_type", "writer", "use", "notes",
]


def main():
    parser = bench_dir_arg(argparse.ArgumentParser(description=__doc__,
                                                   formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--oversample", type=float, default=1.25,
                        help="how many times the needed number to propose (default 1.25)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    parser.add_argument("--add-missing", action="store_true",
                        help="Keep every existing row and append rows only for leaflets that have none yet "
                             "(used when the corpus grew from 31 to 40 leaflets)")
    parser.add_argument("--per-category", type=int, default=1,
                        help="With --add-missing: rows per new leaflet in each category (default 1)")
    args = parser.parse_args()

    out_path = os.path.join(args.dir, "drafting_sheet.csv")
    if args.add_missing:
        return add_missing(out_path, args.per_category)
    if os.path.exists(out_path) and not args.force:
        raise SystemExit(f"⛔ {out_path} exists and may hold the students' work; use --force if you are sure.")

    rng = random.Random(SEED)
    chunks = load_chunks()

    # pool[category][medicine] = [(chunk, sentence), ...]: at most one sentence from each chunk per category
    pool = defaultdict(lambda: defaultdict(list))
    seen = set()  # the same sentence can appear in two overlapping chunks (40-token overlap)
    for ch in chunks:
        by_cat = defaultdict(list)
        for sent in split_sentences(ch["content"]):
            key = (ch["medicine"], sent.lower())
            cat = categorize(sent, ch["section"])
            if cat and key not in seen:
                by_cat[cat].append(sent)
        for cat, sents in list(by_cat.items()):
            # Sentences with a number (dose, duration, temperature) are preferred: they are clearer and give better perturbations
            with_num = [s for s in sents if re.search(r"\d", s)]
            by_cat[cat] = with_num or sents
        for cat, sents in by_cat.items():
            choice = rng.choice(sents)
            seen.add((ch["medicine"], choice.lower()))
            pool[cat][ch["medicine"]].append((ch, choice))

    rows = []
    for cat, (n_supported, _, _) in QUOTAS.items():
        target = math.ceil(n_supported * args.oversample)
        meds = sorted(pool[cat])
        rng.shuffle(meds)
        for m in meds:
            rng.shuffle(pool[cat][m])
        picked, round_i = [], 0
        while len(picked) < target and any(len(pool[cat][m]) > round_i for m in meds):
            for m in meds:
                if len(picked) >= target:
                    break
                if len(pool[cat][m]) > round_i:
                    picked.append(pool[cat][m][round_i])
            round_i += 1
        if len(picked) < target:
            print(f"⚠️ {cat}: found only {len(picked)} of {target}")
        for i, (ch, sent) in enumerate(picked, 1):
            rows.append({
                "draft_id": f"{cat[:4].upper()}-{i:03d}",
                "category": cat,
                "medicine": ch["medicine"],
                "chunk_id": ch["chunk_id"],
                "section": ch["section"],
                "page": ch["page"],
                "candidate_sentence": sent,
                "evidence": ch["content"],
            })
        n_meds = len({r["medicine"] for r in rows if r["category"] == cat})
        print(f"✅ {cat:30} {len(picked):3} candidates (needed {n_supported}) from {n_meds} leaflets")

    write_csv(out_path, rows, FIELDS)
    print(f"\n📄 {out_path}  ({len(rows)} rows)")


def build_pool(chunks, rng, medicines=None):
    """pool[category][medicine] = [(chunk, sentence), ...]: at most one sentence per chunk and category."""
    pool = defaultdict(lambda: defaultdict(list))
    seen = set()  # the same sentence can appear in two overlapping chunks
    for ch in chunks:
        if medicines is not None and ch["medicine"] not in medicines:
            continue
        by_cat = defaultdict(list)
        for sent in split_sentences(ch["content"]):
            key = (ch["medicine"], sent.lower())
            cat = categorize(sent, ch["section"])
            if cat and key not in seen:
                by_cat[cat].append(sent)
        for cat, sents in by_cat.items():
            # Prefer sentences with a number (dose, time, temperature): clearer claims, better perturbations
            with_num = [s for s in sents if re.search(r"\d", s)]
            choice = rng.choice(with_num or sents)
            seen.add((ch["medicine"], choice.lower()))
            pool[cat][ch["medicine"]].append((ch, choice))
    return pool


def add_missing(out_path, per_category):
    """
    Append evidence rows for leaflets that have no row in the drafting sheet yet. Existing rows (and the
    work written in them) are copied unchanged; new draft_ids continue each category's numbering.
    """
    from common import read_csv
    existing = read_csv(out_path)
    fields = list(existing[0].keys())
    have = {r["medicine"] for r in existing}
    chunks = load_chunks()
    missing = sorted({c["medicine"] for c in chunks} - have)
    if not missing:
        print("✅ Every leaflet already has rows in the drafting sheet.")
        return
    print(f"Leaflets with no rows yet ({len(missing)}): {', '.join(missing)}")

    rng = random.Random(SEED)
    pool = build_pool(chunks, rng, medicines=set(missing))
    last_id = defaultdict(int)
    for r in existing:
        last_id[r["category"]] = max(last_id[r["category"]], int(r["draft_id"].split("-")[1]))

    new_rows = []
    for cat in QUOTAS:
        for med in missing:
            options = pool[cat].get(med, [])
            rng.shuffle(options)
            for ch, sent in options[:per_category]:
                last_id[cat] += 1
                new_rows.append({
                    "draft_id": f"{cat[:4].upper()}-{last_id[cat]:03d}",
                    "category": cat, "medicine": med, "chunk_id": ch["chunk_id"],
                    "section": ch["section"], "page": ch["page"],
                    "candidate_sentence": sent, "evidence": ch["content"],
                })
            if not options:
                print(f"⚠️ {med}: no candidate sentence for {cat}")
    write_csv(out_path, existing + new_rows, fields)
    print(f"📄 {out_path}: {len(existing)} existing rows kept, {len(new_rows)} rows added")


if __name__ == "__main__":
    main()
