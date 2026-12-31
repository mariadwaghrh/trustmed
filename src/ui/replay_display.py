# D:\Trustmed\src\ui\replay_display.py
"""
What does a user actually see for each frozen test answer? (audit item AUD-01, 31/12/2026)

Chapter Five evaluates a binary rule: an answer is released only if every claim is Supported. This script checks that
the interface follows the same rule, using the real display path and no model:
  1. build   For the 40 Benchmark B test answers, the saved draft, passages and NLI logits are turned into the same
             report that NLIGuardrail.verify_answer gives, with the frozen settings (T, tau_e, tau_c, max over passages).
             No setting is chosen here and the test answers are not judged again: the decisions are the ones of
             guard_test.json (the script stops if one differs).
  2. record  The UI server runs in replay mode (app.py --replay, normal user mode) and the real page (app.js) is driven
             in headless Edge; for every question the visible text is saved, with the leaflet passages kept apart,
             and the details panel is opened when the page offers it.
  3. check   For every withheld answer: does any sentence of the draft appear on the page outside the leaflet passages?
             For every released answer: are any of its claims failing by the students' labels?
             It also reports what the earlier "partly verified" view (removed on 31/12/2026) would have shown.

  python src/ui/replay_display.py            # all three steps
Outputs in data/benchmarks/benchmark_b/results/replay/.
"""
import csv
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
B = os.path.join(ROOT, "data", "benchmarks", "benchmark_b")
OUT = os.path.join(B, "results", "replay")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PORT, CDP_PORT = 8612, 9335
STATUS = {"supported": "Supported", "insufficient": "Insufficiently supported", "contradicted": "Contradicted"}


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def softmax(z, t):
    z = np.asarray(z, dtype=float) / t
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


def build():
    sel = json.load(open(os.path.join(ROOT, "data", "benchmarks", "benchmark_a", "results", "selection.json"), encoding="utf-8"))
    choice = json.load(open(os.path.join(B, "results", "guard_choice.json"), encoding="utf-8"))
    assert choice["aggregation"] == "max" and choice["unit"] == "passage"
    t, te, tc = sel["temperature"], sel["tau_e"], sel["tau_c"]
    answers = {a["qid"]: a for a in jsonl(os.path.join(B, "results", "answers_unguarded.jsonl"))}
    with open(os.path.join(B, "labels", "claims.csv"), encoding="utf-8-sig", newline="") as f:
        claim_text = {r["claim_id"]: r["claim"] for r in csv.DictReader(f)}
    entries, released_n = [], 0
    for r in jsonl(os.path.join(B, "results", "guard_scores.jsonl")):
        if r["split"] != "test":
            continue
        a = answers[r["qid"]]
        analysis = []
        for c in r["claims"]:
            p = softmax(c["passage"], t)                     # one row per retrieved passage, columns E, C, N
            e_i, c_i = int(p[:, 0].argmax()), int(p[:, 1].argmax())
            e, cc = float(p[e_i, 0]), float(p[c_i, 1])
            st = "contradicted" if cc >= tc else ("supported" if e >= te else "insufficient")
            ev = a["passages"][c_i if st == "contradicted" else e_i]
            analysis.append({"claim": claim_text[c["claim_id"]], "hypothesis": c["hypothesis"], "status": STATUS[st],
                             "E_score": round(e, 4), "C_score": round(cc, 4), "N_score": round(float(p[e_i, 2]), 4),
                             "passage_conflict": e >= te and cc >= tc, "claim_id": c["claim_id"], "gold": c["gold"],
                             "citation": {"medicine": ev["medicine"], "section": ev["section"], "page": ev["page"],
                                          "revision_date": ev.get("revision_date") or "unknown",
                                          "chunk_id": ev["chunk_id"], "supporting_passage": ev["content"]}})
        sts = [x["status"] for x in analysis]
        release = bool(analysis) and all(s == "Supported" for s in sts)
        released_n += release
        entries.append({
            "qid": r["qid"], "question": " ".join(a["question"].split()), "medicine": None,
            "draft": {"answer": a["answer"], "total_sec": a["total_sec"], "hit_length_cap": a["hit_length_cap"]},
            "report": {"final_action": "RELEASE" if release else "ABSTAIN",
                       "overall_status": "Contradicted" if "Contradicted" in sts else
                                         "Insufficiently supported" if not release else "Supported",
                       "claims_analysis": analysis, "guardrail_latency_sec": 0.0},
            "retrieval_sec": a["retrieval_sec"], "total_sec": a["total_sec"]})
    # the decisions must be the frozen ones of Table 5.16 (18 released by claim-level checking)
    test = json.load(open(os.path.join(B, "results", "guard_test.json"), encoding="utf-8"))
    assert released_n == test["answers"]["claim"]["released"], (released_n, test["answers"]["claim"]["released"])
    os.makedirs(OUT, exist_ok=True)
    json.dump(entries, open(os.path.join(OUT, "replay_test.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"build: {len(entries)} test answers, {released_n} released (same as guard_test.json)")
    return entries


def record(entries):
    py = sys.executable
    server = subprocess.Popen([py, os.path.join(HERE, "app.py"), "--replay", os.path.join(OUT, "replay_test.json"),
                               "--port", str(PORT), "--no-browser"], cwd=ROOT,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        import httpx
        for _ in range(120):
            try:
                if httpx.get(f"http://127.0.0.1:{PORT}/api/status", timeout=2).json().get("ready"):
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        qfile = os.path.join(OUT, "_questions.json")
        json.dump([{"qid": e["qid"], "question": e["question"]} for e in entries], open(qfile, "w", encoding="utf-8"))
        subprocess.run(["node", os.path.join(HERE, "replay_record.mjs"), f"http://127.0.0.1:{PORT}/app", qfile,
                        os.path.join(OUT, "visible_test.json"), EDGE, str(CDP_PORT)], check=True)
        os.remove(qfile)
    finally:
        server.terminate()
        server.wait(timeout=20)


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def check(entries):
    seen = {v["qid"]: v for v in json.load(open(os.path.join(OUT, "visible_test.json"), encoding="utf-8"))}
    rows = []
    for e in entries:
        v, an = seen[e["qid"]], e["report"]["claims_analysis"]
        released = e["report"]["final_action"] == "RELEASE"
        page = norm(v["shown"] + " " + (v["details"] or ""))
        on_page = [c for c in an if len(norm(c["claim"])) > 12 and norm(c["claim"]) in page]
        sts = [c["status"] for c in an]
        old_view = (not released) and "Contradicted" not in sts and "Supported" in sts
        old_shown = [c for c in an if old_view and c["status"] == "Supported"]
        rows.append({
            "qid": e["qid"], "decision": e["report"]["final_action"], "claims": len(an),
            "badge": v["badge"].strip(),
            "draft_claims_on_page": len(on_page),
            "failing_claims_on_page": sum(c["gold"] in ("C", "I") for c in on_page),
            "withheld_draft_claims_on_page": 0 if released else len(on_page),
            "leaflet_passages_shown": len(v["passages"]),
            "details_offered": v["toggle_visible"],
            "old_partly_view": old_view, "old_view_claims_shown": len(old_shown),
            "old_view_failing_shown": sum(c["gold"] in ("C", "I") for c in old_shown),
            "old_view_failing_ids": " ".join(c["claim_id"] for c in old_shown if c["gold"] in ("C", "I")),
            # the earlier "Details for the team (not checked)" panel offered every claim of a withheld draft
            "old_details_claims": 0 if released else len(an),
            "old_details_failing": 0 if released else sum(c["gold"] in ("C", "I") for c in an),
            "old_details_failing_marked_supported": " ".join(c["claim_id"] for c in an if not released
                                                             and c["gold"] in ("C", "I") and c["status"] == "Supported"),
        })
    with open(os.path.join(OUT, "display_replay_test.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rel = [r for r in rows if r["decision"] == "RELEASE"]
    wh = [r for r in rows if r["decision"] != "RELEASE"]
    summary = {
        "made": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": "normal user mode (app.py --replay, no --dev)",
        "answers": len(rows), "released": len(rel), "withheld": len(wh),
        "released_failing_claims_on_page": sum(r["failing_claims_on_page"] for r in rel),
        "withheld_draft_claims_on_page": sum(r["withheld_draft_claims_on_page"] for r in wh),
        "withheld_with_details_offered": sum(r["details_offered"] for r in wh),
        "withheld_with_leaflet_passages": sum(r["leaflet_passages_shown"] > 0 for r in wh),
        "old_partly_view_answers": sum(r["old_partly_view"] for r in rows),
        "old_partly_view_claims_shown": sum(r["old_view_claims_shown"] for r in rows),
        "old_partly_view_failing_claims_shown": sum(r["old_view_failing_shown"] for r in rows),
        "old_partly_view_failing_ids": " ".join(r["old_view_failing_ids"] for r in rows if r["old_view_failing_ids"]),
        "old_details_panel_claims_offered": sum(r["old_details_claims"] for r in rows),
        "old_details_panel_failing_claims_offered": sum(r["old_details_failing"] for r in rows),
        "old_details_panel_failing_claims_marked_supported": " ".join(
            r["old_details_failing_marked_supported"] for r in rows if r["old_details_failing_marked_supported"]),
    }
    json.dump(summary, open(os.path.join(OUT, "display_replay_summary.json"), "w", encoding="utf-8"), indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ents = build()
    if "--check-only" not in sys.argv:
        record(ents)
    check(ents)
