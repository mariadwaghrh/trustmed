# D:\Trustmed\evaluation\benchmark_a\final_test.py
"""
تقييم 3 — الامتحان النهائي على الـ test split، مرة وحدة بس (Section 3.12).

بياخد اللي انختار بـ select_on_dev.py (checkpoint + T + τe + τc) بدون أي تعديل، وبيطلع نتائج
الفصل الخامس لـ RQ1 و RQ3:
  - confusion matrix + precision/recall/F1 لكل فئة + macro
  - المقياسين الأساسيين: contradiction recall و false-accept rate (+ false-reject)
  - perturbed مقابل natural لفئة الـ contradicted (§3.5.1)، وحسب الفئة السريرية
  - المعايرة: ECE و Brier لـ E و C، قبل وبعد الـ temperature، + reliability diagrams

الحماية: إذا final_test.json موجود، السكريبت بيرفض يشتغل. إعادة التشغيل بدها --rerun-reason،
والسبب بينحفظ بالملف (مثلاً: bug بالكود، مش "النتيجة ما عجبتنا").

الاستعمال:
  python evaluation/benchmark_a/final_test.py
"""
import argparse
import datetime
import os

import numpy as np

from common import RESULTS_DIR, load_scored, read_json, write_json
from metrics import LABELS, calibration_report, classification_report, decide, reliability_bins, softmax


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=RESULTS_DIR)
    ap.add_argument("--rerun-reason", default=None, help="مطلوب إذا الـ test انشغّل قبل")
    args = ap.parse_args()

    out_path = os.path.join(args.results_dir, "final_test.json")
    history = []
    if os.path.exists(out_path):
        if not args.rerun_reason:
            raise SystemExit("⛔ الـ test انشغّل قبل (final_test.json موجود). الـ test بينستعمل مرة وحدة. "
                             "إذا في سبب حقيقي (bug)، استعملي --rerun-reason \"...\" وبينسجّل.")
        history = read_json(out_path).get("run_history", [])

    sel = read_json(os.path.join(args.results_dir, "selection.json"))
    if sel["tau_e"] is None:
        raise SystemExit("⛔ ما في عتبات مختارة (الشرط ما تحقق على الـ dev). ما في test.")
    rows, logits, gold = load_scored(args.results_dir, sel["model_key"], "test")
    gold = np.asarray(gold, dtype=object)
    t, te_, tc_ = sel["temperature"], sel["tau_e"], sel["tau_c"]
    probs = softmax(logits, t)
    pred = decide(probs, te_, tc_)

    overall = classification_report(gold, pred)
    construction = np.array([r["construction"] for r in rows], dtype=object)
    category = np.array([r["category"] for r in rows], dtype=object)

    # perturbed مقابل natural بفئة الـ contradicted: الفرق = قديش الأداء جاي من "علامات سطحية"
    is_c = gold == "contradicted"
    nat = np.array([c.startswith("natural") for c in construction])
    subsets = {}
    for name, mask in (("contradicted_perturbed", is_c & ~nat), ("contradicted_natural", is_c & nat)):
        subsets[name] = {"n": int(mask.sum()),
                         "contradiction_recall": float(np.mean(pred[mask] == "contradicted")) if mask.any() else None,
                         "released_rate": float(np.mean(pred[mask] == "supported")) if mask.any() else None}
    by_type = {}
    for c in sorted(set(construction[is_c])):
        m = is_c & (construction == c)
        by_type[c] = {"n": int(m.sum()), "contradiction_recall": float(np.mean(pred[m] == "contradicted"))}
    by_category = {c: classification_report(gold[category == c], pred[category == c])
                   for c in sorted(set(category))}

    cal = {"before_temperature": calibration_report(softmax(logits, 1.0), gold),
           "after_temperature": calibration_report(probs, gold)}

    history.append({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                    "reason": args.rerun_reason or "first run"})
    result = {"model": sel["model"], "temperature": t, "tau_e": te_, "tau_c": tc_,
              "overall": overall, "contradicted_subsets": subsets, "contradicted_by_construction": by_type,
              "by_category": by_category, "calibration": cal, "run_history": history}
    write_json(out_path, result)
    _reliability_plot(probs, gold, os.path.join(args.results_dir, "test_reliability.png"))

    # ---------- طباعة ----------
    o = overall
    print(f"Benchmark A — TEST (n={o['n']})  model={sel['model']}  T={t:.3f}  τe={te_}  τc={tc_}\n")
    print(f"  false-accept rate     {o['false_accept_rate']:.3f}   ← الأهم")
    print(f"  contradiction recall  {o['contradiction_recall']:.3f}")
    print(f"  false-reject rate     {o['false_reject_rate']:.3f}")
    print(f"  macro-F1              {o['macro_f1']:.3f}   accuracy {o['accuracy']:.3f}\n")
    print("  confusion (rows = gold, cols = predicted):")
    print("  " + " " * 14 + "".join(f"{l[:12]:>14}" for l in LABELS))
    for lab, row in zip(LABELS, o["confusion_matrix"]):
        print(f"  {lab:14}" + "".join(f"{v:>14}" for v in row))
    print("\n  contradicted: perturbed vs natural")
    for k, v in subsets.items():
        rec = f"{v['contradiction_recall']:.3f}" if v["n"] else "- (ما في items لسا)"
        print(f"    {k:24} n={v['n']:3}  recall={rec}")
    print("\n  calibration (ECE / Brier)    before T        after T")
    for k in ("entailment", "contradiction"):
        b, a = cal["before_temperature"][k], cal["after_temperature"][k]
        print(f"    {k:14}  {b['ece']:.3f} / {b['brier']:.3f}   {a['ece']:.3f} / {a['brier']:.3f}")
    print(f"\n📄 {out_path} + test_reliability.png")


def _reliability_plot(probs, gold, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, col, lab, title in ((axes[0], 0, "supported", "E(c) vs supported"),
                                (axes[1], 1, "contradicted", "C(c) vs contradicted")):
        b = reliability_bins(probs[:, col], (gold == lab).astype(float))
        ax.plot([0, 1], [0, 1], ls="--", color="#999999", lw=1)
        if b:
            ax.plot([x[1] for x in b], [x[2] for x in b], marker="o", color="#1f6f8b")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Mean confidence"); ax.set_ylabel("Observed frequency")
        ax.set_title(title)
    fig.suptitle("Benchmark A test: reliability (after temperature scaling)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
