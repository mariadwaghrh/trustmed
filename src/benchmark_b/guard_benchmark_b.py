# D:\Trustmed\src\benchmark_b\guard_benchmark_b.py
"""
The guardrail on the saved Benchmark B answers (Sections 5.2.3, 5.7, 5.9 and 5.10).

The answers were generated once (answers_unguarded.jsonl) and labelled claim by claim by two students
(labels/claim_gold.csv). Here they are only judged, so every configuration sees exactly the same text.

  python src/benchmark_b/guard_benchmark_b.py score    # raw NLI logits for every claim and passage (slow, once)
  python src/benchmark_b/guard_benchmark_b.py gpu-job  # or: the same pairs for a GPU (B and C together) ...
  python src/benchmark_b/guard_benchmark_b.py score --source data/benchmarks/benchmark_b/results/gpu_job_scores.csv
                                                       # ... and their GPU logits read back (same decisions as the
                                                       # laptop on all 263 A pairs, see gpu_guardrail_comparison)
  python src/benchmark_b/guard_benchmark_b.py choose   # aggregation + evidence unit, on DEV claims only
  python src/benchmark_b/guard_benchmark_b.py test     # Table 5.16 on the 40 TEST answers (once) + time and memory

What comes from elsewhere and is not changed here: the checkpoint, T, tau_e and tau_c (Benchmark A dev,
benchmark_a/results/selection.json).

RULES FIXED BEFORE ANY RESULT IS SEEN (2026-12-30):
  - Claims labelled S are good, C and I are failing. D (the claim only says the leaflet has no information) and
    X (a fragment without meaning) are left out of the claim-level measures.
  - choose: first the aggregation over passages, among max (the default), top1, top2 and concat, with whole passages;
    then the evidence unit (whole passage or single sentences) with that aggregation. Rule for both (Table 5.2):
    the lowest false-accept rate with a false-reject rate of at most 25%; ties by contradiction recall, then macro-F1;
    if still tied, the default (max, whole passage) is kept. No choice is reopened after the next one is made.
  - Answer level (Table 5.16): an answer whose claims are all D (or that has no claim) "declined by itself";
    otherwise its D and X claims are left out and it is fully supported if every other claim is S, failing if any is C or I.
    Unguarded releases everything. Claim-level releases an answer only if every claim the splitter made is Supported.
    Whole-answer checks the joined claims as one hypothesis, with the same aggregation, unit and thresholds.
  - test: the system itself (NLIGuardrail.verify_answer with the chosen settings) is also run on every test answer,
    to measure the time and the peak memory and to check that it takes the same decisions as this script.
"""
import argparse
import datetime
import json
import math
import os
import sys
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
sys.path[:0] = [SRC, os.path.join(SRC, "benchmark_a"), os.path.join(SRC, "benchmark_a", "evaluate")]

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8")

B_DIR = os.path.join(ROOT, "data", "benchmarks", "benchmark_b")
ANSWERS = os.path.join(B_DIR, "results", "answers_unguarded.jsonl")
GOLD = os.path.join(B_DIR, "labels", "claim_gold.csv")
OUT = os.path.join(B_DIR, "results")
SCORES = os.environ.get("B_SCORES") or os.path.join(OUT, "guard_scores.jsonl")   # B_SCORES: another copy, e.g. the GPU one
CHOICE = os.path.join(OUT, "guard_choice.json")
TEST = os.path.join(OUT, "guard_test.json")
SELECTION = os.path.join(ROOT, "data", "benchmarks", "benchmark_a", "results", "selection.json")
GPU_JOB = os.path.join(OUT, "gpu_job.json")             # the pairs of B and C, for the Colab GPU
GPU_SCORES = os.path.join(OUT, "gpu_job_scores.csv")    # pair,e,c,n,tokens back from the GPU

FR_CEILING = 0.25
AGGREGATIONS = ["max", "top1", "top2", "concat"]
UNITS = ["passage", "sentence"]
GOOD, FAILING = {"S"}, {"C", "I"}
TO_LABEL = {"S": "supported", "C": "contradicted", "I": "insufficient"}


# ---------------------------------------------------------------- reading
def read_csv(path):
    import csv
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def answers():
    return [json.loads(l) for l in open(ANSWERS, encoding="utf-8")]


def selection():
    if not os.path.exists(SELECTION):
        raise SystemExit("⛔ no selection.json yet: run benchmark_a/evaluate/select_on_dev.py first.")
    s = json.load(open(SELECTION, encoding="utf-8"))
    if s.get("tau_e") is None:
        raise SystemExit("⛔ selection.json has no thresholds (no point met the false-reject ceiling).")
    return s


# ---------------------------------------------------------------- scoring (raw logits, so T can be applied later)
class Scorer:
    """
    Raw logits [E, C, N] of one model, with the same premise and hypothesis handling as the system.

    source = "model": the model runs here (the laptop).
    source = "record": nothing is scored; every (premise, hypothesis) pair is collected, for the GPU (gpu-job step).
    source = <path of gpu_job_scores.csv>: the logits computed on the GPU for exactly those pairs are read back.
    The splitting, the hypotheses and the premises are always made here, by the system's own code.
    """

    def __init__(self, model_name, source="model"):
        from guardrail import ClaimDecomposer, normalize_leaflet_chunk
        from common import split_sentences
        self.norm = normalize_leaflet_chunk
        self.split_sentences = split_sentences
        self.source = source
        self.pairs = {}
        if source == "model":
            import torch
            from guardrail import NLIGuardrail
            self.torch = torch
            self.g = NLIGuardrail(model_name=model_name)
            lm = self.g.label_map
            self.order = [lm["entailment"], lm["contradiction"], lm["neutral"]]
            torch.manual_seed(42)
        else:
            class _G:   # only the splitter is needed when nothing is scored here
                decomposer = ClaimDecomposer()
            self.g = _G()
            if source != "record":
                job = json.load(open(GPU_JOB, encoding="utf-8"))
                prem, hyp = job["premises"], job["hypotheses"]
                for r in read_csv(source):
                    p, h = job["pairs"][int(r["pair"])]
                    self.pairs[(prem[p], hyp[h])] = ([round(float(r[k]), 6) for k in ("e", "c", "n")], int(r["tokens"]))

    def logits(self, premise, hypothesis):
        if self.source == "record":
            self.pairs.setdefault((premise, hypothesis), None)
            return [0.0, 0.0, 0.0], 0
        if self.source != "model":
            if (premise, hypothesis) not in self.pairs:
                raise SystemExit("⛔ a pair is missing from the GPU scores: make the job again.")
            return self.pairs[(premise, hypothesis)]
        f = self.g.tokenizer(premise, hypothesis, truncation=True, max_length=512, return_tensors="pt")
        n_full = len(self.g.tokenizer(premise, hypothesis, truncation=False)["input_ids"])
        with self.torch.no_grad():
            z = self.g.model(**f).logits[0]
        return [round(float(z[i]), 6) for i in self.order], n_full

    def all_units(self, hypothesis, passages):
        """Every variant needed later, for one hypothesis and the k passages (in retrieval order)."""
        out = {"passage": [], "raw": [], "sentence": [], "concat": None, "max_tokens": 0, "concat_tokens": 0}
        normed = [self.norm(p["content"], p.get("medicine", "")) for p in passages]
        for p, np_text in zip(passages, normed):
            z, n = self.logits(np_text, hypothesis)
            out["passage"].append(z)
            out["max_tokens"] = max(out["max_tokens"], n)
            out["raw"].append(self.logits(p["content"], hypothesis)[0])   # without the list rewriting (Section 4.7.2)
            sents = self.split_sentences(np_text) or [np_text]
            out["sentence"].append([self.logits(s, hypothesis)[0] for s in sents])
        out["concat"], out["concat_tokens"] = self.logits(" ".join(normed), hypothesis)
        return out


def b_rows(sc):
    """Every Benchmark B answer with its claims and all the scored variants."""
    gold = {}
    for r in read_csv(GOLD):
        gold.setdefault(r["qid"], []).append(r)
    t0 = time.perf_counter()
    for i, a in enumerate(answers(), 1):
        claims = sorted(gold.get(a["qid"], []), key=lambda r: int(r["claim_id"].split("-")[1]))
        made = sc.g.decomposer.decompose(a["answer"])
        if [c["claim"] for c in claims] != made:
            raise SystemExit(f"⛔ {a['qid']}: the labelled claims are not what the splitter makes now.")
        row = {"qid": a["qid"], "split": a["split"], "answerable": a["answerable"], "claims": []}
        for c in claims:
            h = sc.g.decomposer.to_hypothesis(c["claim"])
            row["claims"].append({"claim_id": c["claim_id"], "gold": c["gold"], "hypothesis": h,
                                  **sc.all_units(h, a["passages"])})
        whole_h = " ".join(sc.g.decomposer.to_hypothesis(c) for c in made) if made else a["answer"]
        row["whole"] = {"hypothesis": whole_h, **sc.all_units(whole_h, a["passages"])}
        if i % 10 == 0 and sc.source == "model":
            print(f"  {i}/100  ({time.perf_counter() - t0:.0f}s)")
        yield row


def score(args):
    if os.path.exists(SCORES) and not args.force:
        raise SystemExit(f"⛔ {SCORES} exists. Use --force only after a bug.")
    sel = selection()
    sc = Scorer(sel["model"], args.source)
    t0 = time.perf_counter()
    tmp = SCORES + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in b_rows(sc):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    os.replace(tmp, SCORES)
    where = "this computer" if args.source == "model" else f"GPU scores {os.path.basename(args.source)}"
    open(SCORES.replace(".jsonl", "_source.txt"), "w", encoding="utf-8").write(
        f"{datetime.datetime.now().isoformat(timespec='seconds')}  model {sel['model']}  logits from {where}\n")
    print(f"📄 {SCORES} ({time.perf_counter() - t0:.0f}s), model {sel['model']}, logits from {where}")


def gpu_job(args):
    """All the (premise, hypothesis) pairs of Benchmark B and C, for the GPU; nothing is scored here."""
    sys.path.insert(0, os.path.join(ROOT, "src", "benchmark_c"))
    import score_benchmark_c as cb
    sc = Scorer(None, "record")
    for _ in b_rows(sc):
        pass
    cb.score_items(sc)
    prem, hyp, pairs = {}, {}, []
    for p, h in sc.pairs:
        pairs.append([prem.setdefault(p, len(prem)), hyp.setdefault(h, len(hyp))])
    job = {"model": selection()["model"], "premises": list(prem), "hypotheses": list(hyp), "pairs": pairs}
    json.dump(job, open(GPU_JOB, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"📄 {GPU_JOB}: {len(pairs)} pairs ({len(prem)} premises, {len(hyp)} hypotheses), "
          f"{os.path.getsize(GPU_JOB) / 2 ** 20:.1f} MB")


# ---------------------------------------------------------------- decisions from the saved logits
def softmax(z, t):
    z = np.asarray(z, dtype=float) / max(t, 1e-4)
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


def scores_of(entry, aggregation, unit, t, raw=False):
    """(E, C) after aggregation, like NLIGuardrail.classify_claim."""
    if aggregation == "concat":
        p = softmax(entry["concat"], t)
        return float(p[0]), float(p[1])
    per = entry["raw"] if raw else entry["passage"]
    n = {"max": len(per), "top1": 1, "top2": 2}[aggregation]
    if unit == "sentence":
        probs = np.vstack([softmax(np.asarray(s), t) for s in entry["sentence"][:n]])
    else:
        probs = softmax(np.asarray(per[:n]), t)
    return float(probs[:, 0].max()), float(probs[:, 1].max())


def status(e, c, tau_e, tau_c):
    if c >= tau_c:
        return "contradicted"
    return "supported" if e >= tau_e else "insufficient"


def claim_measures(claims, aggregation, unit, sel, raw=False, t=None):
    t = sel["temperature"] if t is None else t
    gold, pred = [], []
    for c in claims:
        if c["gold"] not in GOOD | FAILING:
            continue
        e, cc = scores_of(c, aggregation, unit, t, raw)
        gold.append(TO_LABEL[c["gold"]])
        pred.append(status(e, cc, sel["tau_e"], sel["tau_c"]))
    return measures(gold, pred)


def measures(gold, pred):
    gold, pred = np.asarray(gold, dtype=object), np.asarray(pred, dtype=object)
    bad, good = gold != "supported", gold == "supported"
    rel = pred == "supported"
    f1s = []
    for lab in ("supported", "contradicted", "insufficient"):
        tp = int(np.sum((pred == lab) & (gold == lab)))
        fp = int(np.sum((pred == lab) & (gold != lab)))
        fn = int(np.sum((pred != lab) & (gold == lab)))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    is_c = gold == "contradicted"
    return {
        "n": int(len(gold)), "n_good": int(good.sum()), "n_failing": int(bad.sum()), "n_contradicted": int(is_c.sum()),
        "false_accepts": int((rel & bad).sum()), "false_rejects": int((~rel & good).sum()),
        "false_accept_rate": float((rel & bad).sum() / bad.sum()) if bad.sum() else None,
        "false_reject_rate": float((~rel & good).sum() / good.sum()) if good.sum() else None,
        "contradiction_recall": float(((pred == "contradicted") & is_c).sum() / is_c.sum()) if is_c.sum() else None,
        "macro_f1": float(np.mean(f1s)),
    }


def better(a, b):
    """True if measures a beat b by the rule of Table 5.2 (None counts as a tie)."""
    def key(m):
        feasible = m["false_reject_rate"] is not None and m["false_reject_rate"] <= FR_CEILING
        return (feasible, -(m["false_accept_rate"] or 0.0), m["contradiction_recall"] or 0.0, m["macro_f1"])
    return key(a) > key(b)


def load_scores(split):
    if not os.path.exists(SCORES):
        raise SystemExit("⛔ run the score step first.")
    return [json.loads(l) for l in open(SCORES, encoding="utf-8") if json.loads(l)["split"] == split]


def choose(args):
    sel = selection()
    rows = load_scores("dev")
    claims = [c for r in rows for c in r["claims"]]
    table = {"aggregation": {}, "unit": {}}
    best = "max"
    for agg in AGGREGATIONS:
        table["aggregation"][agg] = m = claim_measures(claims, agg, "passage", sel)
        if agg != "max" and better(m, table["aggregation"][best]):
            best = agg
    unit = "passage"
    if best != "concat":   # concat joins whole passages, so it has no sentence variant
        table["unit"]["passage"] = table["aggregation"][best]
        table["unit"]["sentence"] = m = claim_measures(claims, best, "sentence", sel)
        if better(m, table["unit"]["passage"]):
            unit = "sentence"
    out = {"aggregation": best, "unit": unit, "made": datetime.datetime.now().isoformat(timespec="seconds"),
           "n_dev_claims": table["aggregation"]["max"]["n"], "table": table,
           "from_selection": {k: sel[k] for k in ("model", "temperature", "tau_e", "tau_c")}}
    # Table 5.19 (development data only; nothing here changes a setting)
    out["components"] = {
        "full_system": claim_measures(claims, best, unit, sel),
        "first_passage_only": claim_measures(claims, "top1", unit, sel),
        "first_two_passages": claim_measures(claims, "top2", unit, sel),
        "all_passages_joined": claim_measures(claims, "concat", "passage", sel),
        "single_sentences": claim_measures(claims, best if best != "concat" else "max", "sentence", sel),
        "without_list_rewriting": claim_measures(claims, best, unit if unit == "passage" else "passage", sel, raw=True),
        "no_temperature": claim_measures(claims, best, unit, sel, t=1.0),
    }
    json.dump(out, open(CHOICE, "w", encoding="utf-8"), indent=2)
    print(f"📄 {CHOICE}")
    print(f"   dev claims judged: {out['n_dev_claims']}  ->  aggregation = {best}, evidence unit = {unit}")
    for part in ("aggregation", "unit"):
        for k, m in table[part].items():
            print(f"     {part:11} {k:9} FA {m['false_accepts']}/{m['n_failing']}  FR {m['false_rejects']}/{m['n_good']}"
                  f"  macro-F1 {m['macro_f1']:.3f}")


# ---------------------------------------------------------------- answer level (Table 5.16)
def answer_gold(r):
    labels = [c["gold"] for c in r["claims"]]
    if not labels or all(l == "D" for l in labels):
        return "declined"
    kept = [l for l in labels if l not in ("D", "X")]
    if not kept:
        return "declined"
    return "supported" if all(l == "S" for l in kept) else "failing"


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def released(r, config, ch, sel):
    t, te, tc = sel["temperature"], sel["tau_e"], sel["tau_c"]
    if config == "unguarded":
        return True
    if config == "whole":
        e, c = scores_of(r["whole"], ch["aggregation"], ch["unit"], t)
        return status(e, c, te, tc) == "supported"
    if not r["claims"]:
        return False
    return all(status(*scores_of(c, ch["aggregation"], ch["unit"], t), te, tc) == "supported" for c in r["claims"])


def answer_table(rows, ch, sel):
    out = {}
    for config in ("unguarded", "whole", "claim"):
        n = Counter()
        for r in rows:
            g, rel = answer_gold(r), released(r, config, ch, sel)
            n["released"] += rel
            n[f"{g}_total"] += 1
            n[f"{g}_released"] += rel
            if not r["answerable"]:
                n["unanswerable_total"] += 1
                n["unanswerable_failing_released"] += rel and g == "failing"
        fa, fr = n["failing_released"], n["supported_total"] - n["supported_released"]
        out[config] = {
            **dict(n), "failing_released": fa, "supported_withheld": fr,
            "false_accept_rate": fa / n["failing_total"] if n["failing_total"] else None,
            "false_accept_ci": wilson(fa, n["failing_total"]),
            "false_reject_rate": fr / n["supported_total"] if n["supported_total"] else None,
            "false_reject_ci": wilson(fr, n["supported_total"]),
            "share_of_released_failing": fa / n["released"] if n["released"] else None,
        }
    return out


def test(args):
    if os.path.exists(TEST) and not args.rerun_reason:
        raise SystemExit(f"⛔ {TEST} exists: the test answers are judged once. A real reason (a bug) goes in "
                         f"--rerun-reason and is recorded.")
    sel = selection()
    ch = json.load(open(CHOICE, encoding="utf-8"))
    rows = load_scores("test")
    claims = [c for r in rows for c in r["claims"]]
    result = {"made": datetime.datetime.now().isoformat(timespec="seconds"), "rerun_reason": args.rerun_reason,
              "settings": {**ch["from_selection"], "aggregation": ch["aggregation"], "unit": ch["unit"]},
              "claim_gold_counts": dict(Counter(c["gold"] for c in claims)),
              "claims": claim_measures(claims, ch["aggregation"], ch["unit"], sel),
              "answers": answer_table(rows, ch, sel),
              "max_pair_tokens": max(max(c["max_tokens"] for r in rows for c in r["claims"]),
                                     max(r["whole"]["max_tokens"] for r in rows))}
    result["system_check"] = "pending: run the 'system' step on a quiet laptop" if args.no_system \
        else system_run(rows, ch, sel)
    json.dump(result, open(TEST, "w", encoding="utf-8"), indent=2)
    print(f"📄 {TEST}")
    for k, v in result["answers"].items():
        print(f"   {k:10} released {v['released']:2}  failing released {v['failing_released']}/{v.get('failing_total', 0)}"
              f"  supported withheld {v['supported_withheld']}/{v.get('supported_total', 0)}"
              f"  declined {v.get('declined_total', 0)}")
    s = result["system_check"]
    if isinstance(s, dict):
        print(f"   system run: same decisions {s['same_decisions']}/{s['n']}, guardrail median {s['median_sec']:.2f}s"
              f" (p95 {s['p95_sec']:.2f}s), peak RSS {s['peak_rss_mb']:.0f} MB")


def system(args):
    """Only the timed system run, added to guard_test.json (the judged numbers are not touched)."""
    result = json.load(open(TEST, encoding="utf-8"))
    if isinstance(result.get("system_check"), dict) and not args.rerun_reason:
        raise SystemExit("⛔ the system run is already in guard_test.json.")
    result["system_check"] = system_run(load_scores("test"), json.load(open(CHOICE, encoding="utf-8")), selection())
    result["system_check_made"] = datetime.datetime.now().isoformat(timespec="seconds")
    json.dump(result, open(TEST, "w", encoding="utf-8"), indent=2)
    s = result["system_check"]
    if s:
        print(f"   system run: same decisions {s['same_decisions']}/{s['n']}, guardrail median {s['median_sec']:.2f}s"
              f" (p95 {s['p95_sec']:.2f}s), peak RSS {s['peak_rss_mb']:.0f} MB")


def system_run(rows, ch, sel):
    """The real NLIGuardrail with the chosen settings, timed, on every test answer."""
    if ch["unit"] != "passage":
        print("ℹ️ the system has no sentence unit, so it is not run here")
        return None
    import psutil
    from guardrail import NLIGuardrail
    proc = psutil.Process()
    g = NLIGuardrail(model_name=sel["model"], tau_e=sel["tau_e"], tau_c=sel["tau_c"],
                     temperature=sel["temperature"], aggregation=ch["aggregation"])
    by_qid = {a["qid"]: a for a in answers()}
    times, same, peak = [], 0, proc.memory_info().rss
    for r in rows:
        a = by_qid[r["qid"]]
        rep = g.verify_answer(a["answer"], [{**p, "id": p["chunk_id"]} for p in a["passages"]])
        times.append(rep["guardrail_latency_sec"])
        same += (rep["final_action"] == "RELEASE") == released(r, "claim", ch, sel)
        peak = max(peak, proc.memory_info().rss)
    times.sort()
    return {"n": len(rows), "same_decisions": same, "median_sec": float(np.median(times)),
            "p95_sec": float(times[max(0, math.ceil(0.95 * len(times)) - 1)]), "peak_rss_mb": peak / 2 ** 20}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["score", "gpu-job", "choose", "test", "system"])
    ap.add_argument("--force", action="store_true", help="score: overwrite the saved logits (after a bug only)")
    ap.add_argument("--source", default="model",
                    help="score: 'model' (run the model here) or the path of gpu_job_scores.csv")
    ap.add_argument("--rerun-reason", default=None, help="test: why the test answers are judged again")
    ap.add_argument("--no-system", action="store_true", help="test: leave the timed system run for the 'system' step")
    a = ap.parse_args()
    {"score": score, "gpu-job": gpu_job, "choose": choose, "test": test, "system": system}[a.step](a)
