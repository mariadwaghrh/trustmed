# D:\Trustmed\src\benchmark_a\select_evidence.py
"""
الخطوة 1 — اختيار مقاطع الأدلة وبناء ورقة الكتابة (drafting sheet).

لكل فئة سريرية (Table 3.3) بيختار جمل مرشّحة من النشرات، موزّعة round-robin على الـ 20 نشرة
عشان ما تسيطر نشرة وحدة، وبياخد أكتر من المطلوب (--oversample) عشان الطلاب يقدروا يشيلوا الضعيف.

الناتج: drafting_sheet.csv. الطلاب بيعبّوا:
  claim               جملة لحالها مفهومة، مدعومة مباشرة من الـ evidence (supported)
  insufficient_claim  (اختياري) جملة عن نفس الدواء ما بيحسمها المقطع، لا بيدعمها ولا بيناقضها
  insufficient_type   wrong_attribute | missing_detail | off_label | absent_from_evidence | unestablished_qualifier
  writer              اسم اللي كتب
  use                 y أو n

الاستعمال:
  python src/benchmark_a/select_evidence.py
"""
import argparse
import math
import os
import random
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
    parser.add_argument("--oversample", type=float, default=1.6,
                        help="كم ضعف من المطلوب نرشّح (الافتراضي 1.6)")
    parser.add_argument("--force", action="store_true", help="اكتب فوق ورقة موجودة")
    args = parser.parse_args()

    out_path = os.path.join(args.dir, "drafting_sheet.csv")
    if os.path.exists(out_path) and not args.force:
        raise SystemExit(f"⛔ {out_path} موجود. ممكن يكون فيه شغل الطلاب؛ استعملي --force إذا متأكدة.")

    rng = random.Random(SEED)
    chunks = load_chunks()

    # pool[category][medicine] = [(chunk, sentence), ...]  — جملة وحدة بالكتير من كل chunk لكل فئة
    pool = defaultdict(lambda: defaultdict(list))
    for ch in chunks:
        by_cat = defaultdict(list)
        for sent in split_sentences(ch["content"]):
            cat = categorize(sent, ch["section"])
            if cat:
                by_cat[cat].append(sent)
        for cat, sents in by_cat.items():
            pool[cat][ch["medicine"]].append((ch, rng.choice(sents)))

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
            print(f"⚠️ {cat}: لقيت {len(picked)} بس من {target}")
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
        print(f"✅ {cat:30} {len(picked):3} مرشّح (المطلوب {n_supported}) من {n_meds} نشرة")

    write_csv(out_path, rows, FIELDS)
    print(f"\n📄 {out_path}  ({len(rows)} سطر)")


if __name__ == "__main__":
    main()
