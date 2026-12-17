# D:\Trustmed\src\benchmark_a\select_candidates.py
"""
Step 2b: choose the Benchmark A items from candidates.csv (keep=y), following Table 3.3.

Rules (all decided before any model is scored, and the NLI model is never used to choose):
  - exact counts per category from QUOTAS: supported, controlled contradictions (PERTURBED_SHARE of the
    contradicted quota; the rest are natural errors from Benchmark B), insufficient
  - a claim's supported item and its changed (contradicted) twin are never both chosen: an annotator who
    sees the same passage twice with "X" and "not X" would know the answer without reading
  - leaflets are taken in turn (round robin), so every leaflet is used before any is used again
  - change types are mixed: number changes, contraindication inversions and interaction swaps are taken
    before negation flips, which are the most common and the easiest
  - entity-mismatch insufficient items stay at or under MAX_ENTITY_MISMATCH_SHARE
  - groups listed in --skip are not used (bad candidates found on reading); --swap lets a reviewed
    candidate replace another

Writes keep=y (and copies claim_auto to claim_final where empty) in candidates.csv, and prints a summary.

Usage:
  python src/benchmark_a/select_candidates.py
  python src/benchmark_a/select_candidates.py --skip C0005 C0102
"""
import argparse
import math
import os
import random
from collections import Counter, defaultdict

from common import (MAX_ENTITY_MISMATCH_SHARE, PERTURBED_SHARE, QUOTAS, SEED, bench_dir_arg, read_csv,
                    write_csv)

TYPE_ORDER = ["numerical_alteration", "contraindication_inversion", "interaction_swap", "negation_flip"]


def round_robin(items, key, rng):
    """Order items so that each key (leaflet) appears once before any appears twice."""
    by = defaultdict(list)
    for it in items:
        by[key(it)].append(it)
    keys = sorted(by)
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(by[k])
    out, i = [], 0
    while any(len(by[k]) > i for k in keys):
        out += [by[k][i] for k in keys if len(by[k]) > i]
        i += 1
    return out


def main():
    ap = bench_dir_arg(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--skip", nargs="*", default=[], help="cand_ids not to use")
    ap.add_argument("--replace", nargs="*", default=[],
                    help="keep the current keep=y items and swap only these cand_ids for another item of the "
                         "same category and label (from the leaflet with the fewest items), so items already "
                         "reviewed stay as they are")
    args = ap.parse_args()
    path = os.path.join(args.dir, "candidates.csv")
    rows = read_csv(path)
    fields = list(rows[0].keys())
    if args.replace:
        return replace(path, rows, fields, set(args.replace) | set(args.skip))
    skip = set(args.skip)
    rng = random.Random(SEED)

    for r in rows:
        r["keep"] = ""
    usable = [r for r in rows if r["cand_id"] not in skip]
    chosen = []
    for cat, (n_sup, n_con, n_ins) in QUOTAS.items():
        n_pert = round(n_con * PERTURBED_SHARE)
        cands = [r for r in usable if r["category"] == cat]

        # contradicted first (fewest options): take the change types in turn so the mix stays even,
        # and within a type take the leaflets in turn; one item per claim group
        pert = [r for r in cands if r["intended_label"] == "contradicted" and r["construction"] in TYPE_ORDER]
        queues = {t: round_robin([r for r in pert if r["construction"] == t], lambda r: r["medicine"], rng)
                  for t in TYPE_ORDER}
        con, used_groups = [], set()
        while len(con) < n_pert and any(queues.values()):
            for t in TYPE_ORDER:
                while queues[t] and queues[t][0]["group_id"] in used_groups:
                    queues[t].pop(0)
                if queues[t] and len(con) < n_pert:
                    r = queues[t].pop(0)
                    con.append(r)
                    used_groups.add(r["group_id"])
        con_groups = {r["group_id"] for r in con}

        # supported: never the twin of a chosen contradiction
        sup_pool = [r for r in cands if r["intended_label"] == "supported" and r["group_id"] not in con_groups]
        sup = round_robin(sup_pool, lambda r: r["medicine"], rng)[:n_sup]

        # insufficient: a different passage, so reusing a group is not a give-away; entity mismatch capped
        ins_pool = [r for r in cands if r["intended_label"] == "insufficient"]
        em_cap = math.floor(n_ins * MAX_ENTITY_MISMATCH_SHARE)
        em = [r for r in ins_pool if r["construction"] == "entity_mismatch"][:em_cap]
        other = round_robin([r for r in ins_pool if r["construction"] != "entity_mismatch"], lambda r: r["medicine"], rng)
        ins = (em + other)[:n_ins]

        for part, need, name in ((sup, n_sup, "supported"), (con, n_pert, "contradicted"), (ins, n_ins, "insufficient")):
            if len(part) < need:
                print(f"⚠️ {cat}: only {len(part)} {name} of {need}")
        chosen += sup + con + ins

    for r in chosen:
        r["keep"] = "y"
        if not r["claim_final"].strip():
            r["claim_final"] = r["claim_auto"]
    write_csv(path, rows, fields)

    print(f"chosen {len(chosen)} items")
    print("labels:", dict(Counter(r["intended_label"] for r in chosen)))
    print("constructions:", dict(Counter(r["construction"] for r in chosen)))
    meds = Counter(r["medicine"] for r in chosen)
    print(f"leaflets used: {len(meds)} (min {min(meds.values())}, max {max(meds.values())} items per leaflet)")


def replace(path, rows, fields, bad):
    kept = [r for r in rows if r["keep"] == "y"]
    kept_groups_con = {r["group_id"] for r in kept if r["intended_label"] == "contradicted"}
    kept_groups_sup = {r["group_id"] for r in kept if r["intended_label"] == "supported"}
    per_med = Counter(r["medicine"] for r in kept)
    rejected = {r["cand_id"] for r in rows if "Rejected on review" in r["notes"]} | bad
    for r in rows:
        if r["cand_id"] in bad:
            r["keep"] = "n"
            if "Rejected on review" not in r["notes"]:
                r["notes"] = (r["notes"] + " " if r["notes"] else "") + "Rejected on review: the passage answers the claim."
            per_med[r["medicine"]] -= 1
            pool = [c for c in rows if c["keep"] != "y" and c["cand_id"] not in rejected
                    and c["category"] == r["category"] and c["intended_label"] == r["intended_label"]
                    and (c["intended_label"] != "supported" or c["group_id"] not in kept_groups_con)
                    and (c["intended_label"] != "contradicted" or c["group_id"] not in kept_groups_sup)
                    and c["construction"] != "entity_mismatch"]
            if not pool:
                print(f"⚠️ no replacement for {r['cand_id']}")
                continue
            new = min(pool, key=lambda c: (per_med[c["medicine"]], c["cand_id"]))
            new["keep"] = "y"
            new["claim_final"] = new["claim_final"].strip() or new["claim_auto"]
            new["notes"] = (new["notes"] + " " if new["notes"] else "") + f"Replaces {r['cand_id']}."
            per_med[new["medicine"]] += 1
            print(f"{r['cand_id']} -> {new['cand_id']} ({new['medicine']}, {new['intended_label']})")
    write_csv(path, rows, fields)
    k = [r for r in rows if r["keep"] == "y"]
    print("labels:", dict(Counter(r["intended_label"] for r in k)), "| leaflets:", len({r["medicine"] for r in k}))


if __name__ == "__main__":
    main()
