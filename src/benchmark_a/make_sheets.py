# D:\Trustmed\src\benchmark_a\make_sheets.py
"""
Step 3 — the blind labelling sheets (Section 3.5.4).

Takes the items with keep=y from candidates.csv, gives each one a random item_id, and shares them out:
  each item is labelled by two students independently, and the third is the adjudicator if they still disagree.
  The pairs rotate: (maria, hala) / (hala, leen) / (leen, maria).

The sheets are blind: they show only evidence and claim, not the intended label or how the item was made, in a
different random order for each student.

Also (intra-annotator, §3.5.4): dosage and contraindications are labelled again by the same student in a
separate session (another day), on a round2 sheet in a new order.

Output (in annotation/):
  sheet_<name>_round1.csv, sheet_<name>_round2.csv   -> for the students: fill label (S / C / I / X) and note
  items_key.csv                                       -> the key. No annotator may open it before finishing!

Usage:
  python src/benchmark_a/make_sheets.py
"""
import argparse
import os
import random
from collections import Counter

from common import (ANNOTATORS, QUOTAS, SEED, bench_dir_arg, read_csv, write_csv)

KEY_FIELDS = [
    "item_id", "cand_id", "group_id", "intended_label", "construction", "category",
    "medicine", "chunk_id", "section", "page", "evidence", "claim",
    "annotator_1", "annotator_2", "adjudicator", "intra_check",
]
SHEET_FIELDS = ["item_id", "evidence", "claim", "label", "note"]
INTRA_CATEGORIES = {"dosage_administration", "contraindications_pregnancy"}


def main():
    parser = bench_dir_arg(argparse.ArgumentParser(description=__doc__,
                                                   formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="continue even if the numbers do not match Table 3.3 (for testing only)")
    parser.add_argument("--force", action="store_true", help="overwrite existing sheets")
    args = parser.parse_args()

    ann_dir = os.path.join(args.dir, "annotation")
    key_path = os.path.join(ann_dir, "items_key.csv")
    if os.path.exists(key_path) and not args.force:
        raise SystemExit(f"⛔ {key_path} exists: the sheets were already made. --force deletes the students' labels!")

    rng = random.Random(SEED)
    kept = [r for r in read_csv(os.path.join(args.dir, "candidates.csv"))
            if r.get("keep", "").strip().lower() == "y"]

    # Check the numbers against Table 3.3
    cnt = Counter((r["category"], r["intended_label"]) for r in kept)
    problems = []
    for cat, quota in QUOTAS.items():
        for label, want in zip(("supported", "contradicted", "insufficient"), quota):
            have = cnt[(cat, label)]
            if have != want:
                problems.append(f"   {cat:30} {label:13} have {have}, need {want}")
    if problems:
        print("⚠️ The numbers do not match Table 3.3:\n" + "\n".join(problems))
        if not args.allow_incomplete:
            raise SystemExit("⛔ Fix keep in candidates.csv (or use --allow-incomplete for testing)")
    empty = [r["cand_id"] for r in kept if not r.get("claim_final", "").strip()]
    if empty:
        raise SystemExit(f"⛔ claim_final is empty in: {', '.join(empty[:10])}")

    rng.shuffle(kept)
    pairs = [(ANNOTATORS[i], ANNOTATORS[(i + 1) % 3], ANNOTATORS[(i + 2) % 3]) for i in range(3)]
    key_rows = []
    for i, r in enumerate(kept, 1):
        a1, a2, adj = pairs[i % 3]
        key_rows.append({
            "item_id": f"A{i:03d}", "cand_id": r["cand_id"], "group_id": r["group_id"],
            "intended_label": r["intended_label"], "construction": r["construction"],
            "category": r["category"], "medicine": r["medicine"], "chunk_id": r["chunk_id"],
            "section": r["section"], "page": r["page"], "evidence": r["evidence"],
            "claim": r["claim_final"].strip(),
            "annotator_1": a1, "annotator_2": a2, "adjudicator": adj,
            "intra_check": "y" if r["category"] in INTRA_CATEGORIES else "",
        })
    write_csv(key_path, sorted(key_rows, key=lambda x: x["item_id"]), KEY_FIELDS)

    for name in ANNOTATORS:
        mine = [k for k in key_rows if name in (k["annotator_1"], k["annotator_2"])]
        r1 = [{"item_id": k["item_id"], "evidence": k["evidence"], "claim": k["claim"]} for k in mine]
        rng.shuffle(r1)
        write_csv(os.path.join(ann_dir, f"sheet_{name}_round1.csv"), r1, SHEET_FIELDS)
        intra_ids = {k["item_id"] for k in mine if k["intra_check"] == "y"}
        r2 = [dict(x) for x in r1 if x["item_id"] in intra_ids]
        rng.shuffle(r2)
        write_csv(os.path.join(ann_dir, f"sheet_{name}_round2.csv"), r2, SHEET_FIELDS)
        print(f"✅ {name:6} round1: {len(r1):3} items | round2 (second session): {len(r2):3} items")

    print(f"\n🔑 {key_path}  ({len(key_rows)} items): do not open it before you finish labelling")


if __name__ == "__main__":
    main()
