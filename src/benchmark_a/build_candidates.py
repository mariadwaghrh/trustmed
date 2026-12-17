# D:\Trustmed\src\benchmark_a\build_candidates.py
"""
Step 2 — from the drafting sheet to a list of candidates for review (candidates.csv).

Input:
  drafting_sheet.csv   (after the students filled claim and use=y)
  natural_errors.csv   (optional) natural errors from the model's unguarded answers, in the model's own words:
                       claim, chunk_id, category, source[, intended_label]

Each supported claim gives:
  - supported      : the claim with the same passage
  - contradicted   : a controlled change of the claim (perturb.py) with the same passage
  - insufficient   : (a) the same claim with the closest other passage of the same leaflet that does not contain it (hard negative)
                     (b) the insufficient_claim written by the student, with the same passage
                     (c) a small number with a passage about another medicine (entity mismatch, ≤10%)

All items of one group (group_id = draft_id) stay together, so split.py puts them on the same side (§3.12).

The students then review candidates.csv:
  claim_final  fix the wording if needed (without changing the intended meaning)
  keep         y for the items you want (the numbers of Table 3.3 must be reached)

Usage:
  python src/benchmark_a/build_candidates.py
"""
import argparse
import os
import random
import re
from collections import Counter, defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from common import (MAX_ENTITY_MISMATCH_SHARE, PERTURBED_SHARE, QUOTAS, SEED,
                    bench_dir_arg, load_chunks, read_csv, write_csv)
from perturb import perturb

FIELDS = [
    "cand_id", "group_id", "intended_label", "construction", "category", "medicine",
    "chunk_id", "section", "page", "evidence", "claim_auto", "claim_final",
    "keep", "reviewer", "notes",
]


def _chunk_index(chunk_id: str) -> tuple[str, int]:
    stem, n = chunk_id.rsplit("-", 1)
    return stem, int(n)


def main():
    parser = bench_dir_arg(argparse.ArgumentParser(description=__doc__,
                                                   formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--force", action="store_true", help="overwrite an existing candidates.csv")
    args = parser.parse_args()

    out_path = os.path.join(args.dir, "candidates.csv")
    if os.path.exists(out_path) and not args.force:
        raise SystemExit(f"⛔ {out_path} exists and may hold the students' review; use --force if you are sure.")

    rng = random.Random(SEED)
    chunks = load_chunks()
    by_id = {c["chunk_id"]: c for c in chunks}

    drafts = [r for r in read_csv(os.path.join(args.dir, "drafting_sheet.csv"))
              if r.get("use", "").strip().lower() == "y" and r.get("claim", "").strip()]
    if not drafts:
        raise SystemExit("⛔ no row in drafting_sheet.csv has a claim and use=y")

    # TF-IDF over all the chunks, to find the closest other passage (hard insufficient)
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    mat = vec.fit_transform([c["content"] for c in chunks])
    pos_of = {c["chunk_id"]: i for i, c in enumerate(chunks)}

    def item(group, label, construction, d, chunk, claim):
        return {
            "group_id": group, "intended_label": label, "construction": construction,
            "category": d["category"], "medicine": chunk["medicine"],
            "chunk_id": chunk["chunk_id"], "section": chunk["section"], "page": chunk["page"],
            "evidence": chunk["content"], "claim_auto": claim, "claim_final": claim,
        }

    rows = []
    for d in drafts:
        src = by_id.get(d["chunk_id"])
        if src is None:
            print(f"⚠️ {d['draft_id']}: chunk_id {d['chunk_id']} not found, skipped")
            continue
        claim = d["claim"].strip()
        g = d["draft_id"]
        rows.append(item(g, "supported", "original", d, src, claim))

        p = perturb(claim, d["category"])
        if p:
            rows.append(item(g, "contradicted", p[0], d, src, p[1]))

        # (a) the closest passage of the same leaflet, not the same one or its neighbours (the 40-token overlap can repeat the text)
        stem, n = _chunk_index(src["chunk_id"])
        q = vec.transform([claim])
        sims = cosine_similarity(q, mat)[0]
        best, best_sim = None, -1.0
        for c in chunks:
            s2, n2 = _chunk_index(c["chunk_id"])
            if s2 != stem or abs(n2 - n) <= 1:
                continue
            s = sims[pos_of[c["chunk_id"]]]
            if s > best_sim:
                best, best_sim = c, s
        if best is not None:
            rows.append(item(g, "insufficient", "same_medicine_nearest_other_chunk", d, best, claim))

        # (b) the insufficient claim written by the student
        if d.get("insufficient_claim", "").strip():
            itype = d.get("insufficient_type", "").strip() or "unspecified"
            rows.append(item(g, "insufficient", f"handwritten:{itype}", d, src, d["insufficient_claim"].strip()))

        # (c) entity mismatch: the same section of another medicine (limited to ≤10% below)
        others = [c for c in chunks if c["medicine"] != src["medicine"] and c["section"] == src["section"]]
        if others:
            rows.append(item(g, "insufficient", "entity_mismatch", d, rng.choice(others), claim))

    # entity mismatch: only a minority
    for cat, (_, _, n_ins) in QUOTAS.items():
        em = [r for r in rows if r["category"] == cat and r["construction"] == "entity_mismatch"]
        cap = max(1, int(n_ins * MAX_ENTITY_MISMATCH_SHARE))
        rng.shuffle(em)
        for r in em[cap:]:
            rows.remove(r)

    # Natural errors (optional)
    nat_path = os.path.join(args.dir, "natural_errors.csv")
    if os.path.exists(nat_path):
        for i, r in enumerate(read_csv(nat_path), 1):
            ch = by_id.get(r["chunk_id"].strip())
            if ch is None:
                print(f"⚠️ natural_errors row {i}: chunk_id not found")
                continue
            label = (r.get("intended_label") or "contradicted").strip().lower()
            d = {"category": r["category"].strip()}
            rows.append(item(f"NAT-{i:03d}", label, f"natural:{r.get('source', '').strip()}", d, ch, r["claim"].strip()))

    for i, r in enumerate(rows, 1):
        r["cand_id"] = f"C{i:04d}"
    write_csv(out_path, rows, FIELDS)

    # Report against Table 3.3
    print(f"📄 {out_path}  ({len(rows)} candidates)\n")
    print(f"{'category':30} {'supp':>11} {'contr(pert)':>13} {'contr(nat)':>12} {'insuff':>11}")
    cnt = Counter((r["category"], r["intended_label"], r["construction"].split(":")[0] == "natural") for r in rows)
    for cat, (s, c, n) in QUOTAS.items():
        pert_target = round(c * PERTURBED_SHARE)
        sup = cnt[(cat, "supported", False)]
        cp = cnt[(cat, "contradicted", False)]
        cn = cnt[(cat, "contradicted", True)]
        ins = cnt[(cat, "insufficient", False)] + cnt[(cat, "insufficient", True)]
        print(f"{cat:30} {sup:>4}/{s:<6} {cp:>5}/{pert_target:<7} {cn:>5}/{c - pert_target:<6} {ins:>4}/{n:<6}")
    types = Counter(r["construction"] for r in rows if r["intended_label"] == "contradicted")
    print("\ncontradicted types:", dict(types))
    if not os.path.exists(nat_path):
        print("ℹ️ no natural_errors.csv yet: the natural errors (30–50% of contradicted) come from the model's "
              "unguarded answers to Benchmark B.")


if __name__ == "__main__":
    main()
