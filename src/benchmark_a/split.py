# D:\Trustmed\src\benchmark_a\split.py
"""
الخطوة 5 — تقسيم Benchmark A: development 60% / test 40% + 5 folds جوا الـ development (Section 3.12).

منع التسريب (leakage):
  - التقسيم على مستوى النشرة: كل items نفس الدواء بنفس الجهة (document-level held-out).
  - هيك كمان كل claim أصلي مع كل الـ perturbations تبعته بنفس الجهة، لأنهم من نفس النشرة.
    (السكريبت بيتأكد من هالشي صراحة على group_id.)

مع 20 نشرة بس، التقسيم بالضبط 60:40 حسب label × category مش دايماً ممكن، فبنجرب كتير
تقسيمات عشوائية (seed ثابت) وبناخد الأقرب للتوزيع بـ Table 3.3، وبنطبع الفرق.

الـ test بينستعمل مرة وحدة بس، للنتائج النهائية. كل اختيارات الـ checkpoint والـ aggregation
والـ calibration والعتبات بتنعمل على الـ dev بـ 5-fold CV.

الاستعمال:
  python src/benchmark_a/split.py
"""
import argparse
import os
import random
from collections import Counter, defaultdict

from sklearn.model_selection import StratifiedGroupKFold

from common import LABELS, QUOTAS, SEED, bench_dir_arg, read_csv, write_csv

TEST_SHARE = 0.40
N_TRIALS = 20000
N_FOLDS = 5


def _score(test_meds, cells_by_med, totals):
    """مجموع الفرق عن 40% بكل خلية (label × category) + وزن إضافي للحجم الكلي."""
    test_cells = Counter()
    for m in test_meds:
        test_cells.update(cells_by_med[m])
    err = 0.0
    for cell, tot in totals.items():
        err += abs(test_cells[cell] / tot - TEST_SHARE)
    n_test = sum(test_cells.values())
    n_all = sum(totals.values())
    return err + 5 * abs(n_test / n_all - TEST_SHARE)


def main():
    parser = bench_dir_arg(argparse.ArgumentParser(description=__doc__,
                                                   formatter_class=argparse.RawDescriptionHelpFormatter))
    args = parser.parse_args()
    rows = read_csv(os.path.join(args.dir, "benchmark_a_final.csv"))
    rng = random.Random(SEED)

    groups_meds = defaultdict(set)
    for r in rows:
        groups_meds[r["group_id"]].add(r["medicine"])
    # الـ entity_mismatch: الـ evidence من دواء تاني، بس الـ group لازم يضل مع نشرة الـ claim الأصلي
    origin_med = {}
    for r in rows:
        if r["construction"] != "entity_mismatch":
            origin_med.setdefault(r["group_id"], r["medicine"])
    for r in rows:
        r["split_medicine"] = origin_med.get(r["group_id"], r["medicine"])

    cells_by_med = defaultdict(Counter)
    totals = Counter()
    for r in rows:
        cell = (r["gold_label"], r["category"])
        cells_by_med[r["split_medicine"]][cell] += 1
        totals[cell] += 1

    meds = sorted(cells_by_med)
    n_test_meds = round(len(meds) * TEST_SHARE)
    best, best_s = None, float("inf")
    for _ in range(N_TRIALS):
        cand = frozenset(rng.sample(meds, n_test_meds))
        s = _score(cand, cells_by_med, totals)
        if s < best_s:
            best, best_s = cand, s

    for r in rows:
        r["split"] = "test" if r["split_medicine"] in best else "dev"
        r["fold"] = ""

    # فحص التسريب: ولا group بالجهتين
    sides = defaultdict(set)
    for r in rows:
        sides[r["group_id"]].add(r["split"])
    leaked = [g for g, s in sides.items() if len(s) > 1]
    assert not leaked, f"تسريب! groups بالجهتين: {leaked[:5]}"

    # 5 folds جوا الـ dev: stratified على الـ label، groups = النشرة
    dev = [r for r in rows if r["split"] == "dev"]
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, idx) in enumerate(sgkf.split(dev, [r["gold_label"] for r in dev],
                                               [r["split_medicine"] for r in dev])):
        for i in idx:
            dev[i]["fold"] = str(fold)

    fields = ["item_id", "split", "fold", "group_id", "gold_label", "intended_label", "construction",
              "category", "medicine", "split_medicine", "chunk_id", "section", "page", "evidence", "claim"]
    out = os.path.join(args.dir, "benchmark_a_split.csv")
    write_csv(out, sorted(rows, key=lambda r: r["item_id"]), fields)

    # تقرير
    n_test = sum(r["split"] == "test" for r in rows)
    print(f"📄 {out}\n   dev={len(rows) - n_test}  test={n_test}  ({n_test / len(rows):.1%} test)")
    print(f"   نشرات الـ test ({len(best)}): {', '.join(sorted(best))}\n")
    print(f"   {'category':30}" + "".join(f"{l[:5]:>12}" for l in LABELS) + "   (نسبة الـ test بكل خلية)")
    for cat in QUOTAS:
        line = ""
        for lab in LABELS:
            tot = totals[(lab, cat)]
            t = sum(cells_by_med[m][(lab, cat)] for m in best)
            line += f"{(f'{t}/{tot}' if tot else '-'):>12}"
        print(f"   {cat:30}{line}")
    print("\n   الـ folds (dev):")
    for f in range(N_FOLDS):
        fr = [r for r in dev if r["fold"] == str(f)]
        print(f"     fold {f}: n={len(fr):3}  نشرات={len({r['split_medicine'] for r in fr})}  "
              f"{dict(Counter(r['gold_label'] for r in fr))}")


if __name__ == "__main__":
    main()
