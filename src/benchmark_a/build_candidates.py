# D:\Trustmed\src\benchmark_a\build_candidates.py
"""
الخطوة 2 — من ورقة الكتابة لقائمة مرشّحين للمراجعة (candidates.csv).

المدخلات:
  drafting_sheet.csv   (بعد ما الطلاب عبّوا claim و use=y)
  natural_errors.csv   (اختياري) أخطاء طبيعية من جواب الموديل بدون guardrail، بنفس صياغة الموديل:
                       claim, chunk_id, category, source[, intended_label]

لكل claim مدعوم بيطلع:
  - supported      : الـ claim مع نفس المقطع
  - contradicted   : تعديل متحكم فيه للـ claim (perturb.py) مع نفس المقطع
  - insufficient   : (أ) نفس الـ claim مع أقرب مقطع تاني من نفس النشرة ما بيحتويه (hard negative)
                     (ب) الـ insufficient_claim اللي كتبه الطالب مع نفس المقطع
                     (ج) عدد قليل مع مقطع من دواء تاني (entity mismatch، ≤10%)

كل الـ items بنفس المجموعة (group_id = draft_id) عشان split.py يحطهم بنفس الجهة (§3.12).

الطلاب بعدين بيراجعوا candidates.csv:
  claim_final  صلّحوا الصياغة إذا لزم (بدون ما يغيّروا المعنى المقصود)
  keep         y للـ items اللي بدهم إياها (لازم توصلوا للأعداد بـ Table 3.3)

الاستعمال:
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
    parser.add_argument("--force", action="store_true", help="اكتب فوق candidates.csv موجود")
    args = parser.parse_args()

    out_path = os.path.join(args.dir, "candidates.csv")
    if os.path.exists(out_path) and not args.force:
        raise SystemExit(f"⛔ {out_path} موجود وممكن فيه مراجعة الطلاب؛ استعملي --force إذا متأكدة.")

    rng = random.Random(SEED)
    chunks = load_chunks()
    by_id = {c["chunk_id"]: c for c in chunks}

    drafts = [r for r in read_csv(os.path.join(args.dir, "drafting_sheet.csv"))
              if r.get("use", "").strip().lower() == "y" and r.get("claim", "").strip()]
    if not drafts:
        raise SystemExit("⛔ ما في ولا سطر فيه claim و use=y بـ drafting_sheet.csv")

    # TF-IDF على كل الـ chunks عشان نلاقي أقرب مقطع تاني (hard insufficient)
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
            print(f"⚠️ {d['draft_id']}: chunk_id {d['chunk_id']} مش موجود، تخطيته")
            continue
        claim = d["claim"].strip()
        g = d["draft_id"]
        rows.append(item(g, "supported", "original", d, src, claim))

        p = perturb(claim, d["category"])
        if p:
            rows.append(item(g, "contradicted", p[0], d, src, p[1]))

        # (أ) أقرب مقطع من نفس النشرة، مش نفس المقطع ولا جيرانه (التداخل 40 token ممكن يكرر النص)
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

        # (ب) الـ insufficient اللي كتبه الطالب
        if d.get("insufficient_claim", "").strip():
            itype = d.get("insufficient_type", "").strip() or "unspecified"
            rows.append(item(g, "insufficient", f"handwritten:{itype}", d, src, d["insufficient_claim"].strip()))

        # (ج) entity mismatch: نفس القسم من دواء تاني (بنحدّه بعدين لـ ≤10%)
        others = [c for c in chunks if c["medicine"] != src["medicine"] and c["section"] == src["section"]]
        if others:
            rows.append(item(g, "insufficient", "entity_mismatch", d, rng.choice(others), claim))

    # entity mismatch: أقلية بس
    for cat, (_, _, n_ins) in QUOTAS.items():
        em = [r for r in rows if r["category"] == cat and r["construction"] == "entity_mismatch"]
        cap = max(1, int(n_ins * MAX_ENTITY_MISMATCH_SHARE))
        rng.shuffle(em)
        for r in em[cap:]:
            rows.remove(r)

    # الأخطاء الطبيعية (اختياري)
    nat_path = os.path.join(args.dir, "natural_errors.csv")
    if os.path.exists(nat_path):
        for i, r in enumerate(read_csv(nat_path), 1):
            ch = by_id.get(r["chunk_id"].strip())
            if ch is None:
                print(f"⚠️ natural_errors سطر {i}: chunk_id مش موجود")
                continue
            label = (r.get("intended_label") or "contradicted").strip().lower()
            d = {"category": r["category"].strip()}
            rows.append(item(f"NAT-{i:03d}", label, f"natural:{r.get('source', '').strip()}", d, ch, r["claim"].strip()))

    for i, r in enumerate(rows, 1):
        r["cand_id"] = f"C{i:04d}"
    write_csv(out_path, rows, FIELDS)

    # تقرير مقابل Table 3.3
    print(f"📄 {out_path}  ({len(rows)} مرشّح)\n")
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
    print("\nأنواع الـ contradicted:", dict(types))
    if not os.path.exists(nat_path):
        print("ℹ️ ما في natural_errors.csv لسا: الأخطاء الطبيعية (30–50% من الـ contradicted) بتيجي من جواب "
              "الموديل بدون guardrail على Benchmark B.")


if __name__ == "__main__":
    main()
