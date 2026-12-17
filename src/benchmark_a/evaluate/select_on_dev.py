# D:\Trustmed\src\benchmark_a\evaluate\select_on_dev.py
"""
Evaluation 2 — every decision on the development split only (Section 3.12). The test part is never read here.

The order is fixed and written in advance, and no decision is reopened after the next one is made:
  1. The checkpoint (if there are scores for both base and small): base, unless it exceeds the latency limit per pair;
     if both are under the limit, the one with the higher macro-F1 (argmax) on dev.
  2. temperature scaling: one T that lowers the NLL on dev.
  3. The thresholds τe and τc: a 0.05..0.95 grid, and the lowest false-accept with false-reject ≤ 25%.
     Ties: contradiction recall, then macro-F1.

Each decision is repeated with 5-fold CV inside dev: for each fold we choose on the other 4 and measure on that fold,
and print the variation between folds, so that an unstable choice is visible (§3.12).

Note: comparing the aggregation methods (max / top1 / top2 / concat) needs more than one passage per claim,
which Benchmark A does not have (one passage per claim), so it is done on the retrieved passages of Benchmark B.

Usage:
  python src/benchmark_a/evaluate/select_on_dev.py --max-pair-latency 1.0
"""
import argparse
import os

import numpy as np

from common import MODELS, RESULTS_DIR, load_scored, model_slug, read_csv, write_csv, write_json
from metrics import (FR_CEILING, classification_report, decide, fit_temperature,
                     select_operating_point, softmax, sweep, calibration_report)


def choose_checkpoint(results_dir, max_latency):
    have = [m for m in ("base", "small")
            if os.path.exists(os.path.join(results_dir, f"scores_{model_slug(m)}.csv"))]
    if not have:
        raise SystemExit("⛔ no score files. Run score_pairs.py first.")
    info = {}
    for m in have:
        rows, logits, gold = load_scored(results_dir, m, "dev")
        lat = float(np.median([float(r["latency_sec"]) for r in
                               read_csv(os.path.join(results_dir, f"scores_{model_slug(m)}.csv"))]))
        pred = np.array(["supported", "contradicted", "insufficient"], dtype=object)[logits.argmax(1)]
        info[m] = {"median_latency_sec": lat,
                   "dev_macro_f1_argmax": classification_report(gold, pred)["macro_f1"],
                   "within_latency_limit": lat <= max_latency}
    ok = [m for m in have if info[m]["within_latency_limit"]]
    if "base" in ok:
        chosen, why = "base", "base checkpoint within latency limit (default choice, §3.7)"
    elif ok:
        chosen = max(ok, key=lambda m: info[m]["dev_macro_f1_argmax"])
        why = "base over latency limit; best dev macro-F1 among feasible"
    else:
        chosen, why = min(have, key=lambda m: info[m]["median_latency_sec"]), \
            "no checkpoint within latency limit; fastest used — report this"
    return chosen, why, info


def select(logits, gold):
    """T, then the thresholds, on the same data."""
    t = fit_temperature(logits, gold)
    rows = sweep(softmax(logits, t), gold)
    return t, rows, select_operating_point(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-pair-latency", type=float, default=1.0,
                    help="latency limit per pair in seconds (fixed in advance, §3.7)")
    ap.add_argument("--results-dir", default=RESULTS_DIR)
    args = ap.parse_args()

    model, why, ckpt_info = choose_checkpoint(args.results_dir, args.max_pair_latency)
    print(f"1) checkpoint: {MODELS[model]}  ({why})")
    for m, v in ckpt_info.items():
        print(f"     {m:5}  latency={v['median_latency_sec']:.3f}s  dev macro-F1(argmax)={v['dev_macro_f1_argmax']:.3f}")

    rows, logits, gold = load_scored(args.results_dir, model, "dev")
    gold = np.asarray(gold, dtype=object)
    folds = np.array([r["fold"] for r in rows])

    # ---------- 5-fold CV ----------
    cv = []
    for f in sorted(set(folds)):
        tr, te = folds != f, folds == f
        t, _, op = select(logits[tr], gold[tr])
        if op is None:
            cv.append({"fold": f, "temperature": t, "feasible": False})
            continue
        rep = classification_report(gold[te], decide(softmax(logits[te], t), op["tau_e"], op["tau_c"]))
        cv.append({"fold": f, "temperature": round(t, 3), "tau_e": op["tau_e"], "tau_c": op["tau_c"],
                   "held_out_false_accept": rep["false_accept_rate"],
                   "held_out_false_reject": rep["false_reject_rate"],
                   "held_out_contradiction_recall": rep["contradiction_recall"],
                   "held_out_macro_f1": rep["macro_f1"], "n_held_out": rep["n"], "feasible": True})

    # ---------- the final choice on all of dev ----------
    t, sweep_rows, op = select(logits, gold)
    print(f"2) temperature T = {t:.3f}")
    cal_before = calibration_report(softmax(logits, 1.0), gold)
    cal_after = calibration_report(softmax(logits, t), gold)
    print(f"     dev ECE  E: {cal_before['entailment']['ece']:.3f} → {cal_after['entailment']['ece']:.3f}"
          f" | C: {cal_before['contradiction']['ece']:.3f} → {cal_after['contradiction']['ece']:.3f}")

    if op is None:
        print(f"3) ❌ no (τe, τc) meets false-reject ≤ {FR_CEILING:.0%} on dev. "
              "By §3.12 the condition is reported, not relaxed.")
    else:
        print(f"3) τe = {op['tau_e']}  τc = {op['tau_c']}  →  dev: FA={op['false_accept_rate']:.3f}  "
              f"FR={op['false_reject_rate']:.3f}  C-recall={op['contradiction_recall']:.3f}  "
              f"macro-F1={op['macro_f1']:.3f}")

    feas = [c for c in cv if c["feasible"]]
    print(f"\n   5-fold CV (choose on 4 folds, measure on the fifth):")
    for c in cv:
        if c["feasible"]:
            print(f"     fold {c['fold']}: T={c['temperature']:.2f} τe={c['tau_e']} τc={c['tau_c']} | "
                  f"FA={c['held_out_false_accept']:.3f} FR={c['held_out_false_reject']:.3f} (n={c['n_held_out']})")
        else:
            print(f"     fold {c['fold']}: no point meets the condition")
    if feas:
        for key in ("tau_e", "tau_c", "held_out_false_accept", "held_out_false_reject"):
            v = np.array([c[key] for c in feas])
            print(f"     {key:24} mean={v.mean():.3f}  sd={v.std(ddof=1) if len(v) > 1 else 0:.3f}")

    slug = model_slug(model)
    write_csv(os.path.join(args.results_dir, f"dev_sweep_{slug}.csv"), sweep_rows, list(sweep_rows[0]))
    write_json(os.path.join(args.results_dir, "selection.json"), {
        "model_key": model, "model": MODELS[model], "checkpoint_reason": why, "checkpoints": ckpt_info,
        "temperature": t, "tau_e": op["tau_e"] if op else None, "tau_c": op["tau_c"] if op else None,
        "fr_ceiling": FR_CEILING, "dev_operating_point": op, "cv": cv,
        "dev_calibration_before": cal_before, "dev_calibration_after": cal_after,
        "n_dev": int(len(gold)),
    })
    _plot(sweep_rows, op, os.path.join(args.results_dir, f"dev_tradeoff_{slug}.png"))
    print(f"\n📄 selection.json + dev_sweep + dev_tradeoff.png in {args.results_dir}")


def _plot(rows, op, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fr = [r["false_reject_rate"] for r in rows]
    fa = [r["false_accept_rate"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(fr, fa, s=10, alpha=0.4, color="#7a8aa0", label="(τe, τc) grid")
    ax.axvline(FR_CEILING, ls="--", color="#b04a4a", lw=1, label=f"FR ceiling {FR_CEILING:.0%}")
    if op:
        ax.scatter([op["false_reject_rate"]], [op["false_accept_rate"]], s=80, color="#1f6f8b",
                   zorder=3, label=f"selected τe={op['tau_e']}, τc={op['tau_c']}")
    ax.set_xlabel("False-reject rate (supported claims suppressed)")
    ax.set_ylabel("False-accept rate (unsupported/contradicted released)")
    ax.set_title("Benchmark A dev: threshold trade-off")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
