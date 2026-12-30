"""
Builds a static copy of the interface with saved answers, for GitHub Pages.

  python src/ui/build_demo.py --answers   # asks the running interface the questions below and saves the results
  python src/ui/build_demo.py             # writes demo_site/ from the saved results

GitHub Pages only serves files, so the demo cannot answer a new question. Every page says so.
The site is public, therefore it contains no leaflet PDF and no full passage: each claim shows only the few lines
that match it best, with a link to the leaflet on emc. Only smoke-test questions are used, never Benchmark B questions.
Run both steps again after the thresholds are chosen.
"""
import argparse
import csv
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
STATIC = os.path.join(HERE, "static")
SAVED = os.path.join(HERE, "demo_answers.json")
OUT = os.path.join(ROOT, "demo_site")
QUESTIONS = os.path.join(ROOT, "data", "benchmarks", "smoke_test_questions.csv")
MANIFEST = os.path.join(ROOT, "data", "medical", "raw", "manifest.csv")
SERVER = "http://127.0.0.1:8600"
# The four questions on the first page of the interface
IDS = ["s04", "s06", "s02", "u01"]
NOTE = "Demo with saved answers. It cannot answer new questions, and it is not medical advice."

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_answers():
    import httpx
    info = httpx.get(f"{SERVER}/api/info").json()
    answers = []
    rows = {r["id"]: r for r in read_csv(QUESTIONS)}
    for q in (rows[i] for i in IDS):
        body = {"question": q["question"], "medicine": q["medicine"], "confirmed": True}
        r = httpx.post(f"{SERVER}/api/ask", json=body, timeout=600)
        r.raise_for_status()
        events = [json.loads(x) for x in r.text.splitlines() if x.strip()]
        if events[-1]["type"] != "result":
            raise SystemExit(f"No result for {q['id']}: {events[-1]}")
        result = events[-1]["result"]
        print(q["id"], "released" if result["released"] else "held back", f"{result['times']['total']} s")
        answers.append(result)
    with open(SAVED, "w", encoding="utf-8") as f:
        json.dump({"info": info, "answers": answers}, f, ensure_ascii=False, indent=1)


def words(text):
    """The words that carry the meaning, cut to five letters so that 'contain' matches 'containing'."""
    return {w[:5] for w in re.findall(r"[a-z]{4,}|\d+", text.lower())}


def excerpt(claim: str, passage: str, size: int = 34) -> str:
    """The part of the passage (34 words) that covers the most words of the claim."""
    text, want = passage.split(), words(claim)
    score = lambda i: len(words(" ".join(text[i:i + size])) & want)
    starts = range(max(1, len(text) - size + 1))
    best = max(map(score, starts))
    good = [i for i in starts if score(i) == best]
    at = good[len(good) // 2]          # the middle one keeps the matching words away from the edges
    return f"{'… ' if at else ''}{' '.join(text[at:at + size])}{' …' if at + size < len(text) else ''}"


def build():
    with open(SAVED, encoding="utf-8") as f:
        data = json.load(f)
    product_page = {r["filename"]: r["emc_product_page"] for r in read_csv(MANIFEST)}
    emc = lambda url: product_page[url.split("/")[-1].split("#")[0]]
    for x in data["info"]["leaflets"]:
        x["pdf"] = emc(x["pdf"])
    for a in data["answers"]:
        for c in a["claims"]:
            c["pdf"] = emc(c["pdf"]) if c["pdf"] else None
            c["passage"] = excerpt(c["claim"], c["passage"]) if c["passage"] else None
            c.pop("hypothesis", None)

    os.makedirs(OUT, exist_ok=True)
    shutil.copy(os.path.join(STATIC, "style.css"), OUT)
    shutil.copy(os.path.join(STATIC, "snak.png"), OUT)   # the background picture style.css uses
    shutil.copy(os.path.join(STATIC, "results_poster.png"), OUT)   # the results poster on the home page

    def page(name, changes):
        with open(os.path.join(STATIC, name), encoding="utf-8") as f:
            text = f.read()
        for old, new, count in changes:
            if text.count(old) != count:
                raise SystemExit(f"{name} changed: '{old[:50]}' found {text.count(old)} times, expected {count}")
            text = text.replace(old, new)
        with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    page("index.html", [
        ('href="/static/style.css?v=20261230f"', 'href="style.css"', 1),
        ('src="/static/results_poster.png"', 'src="results_poster.png"', 1),
        ('href="/app"', 'href="app.html"', 2),
        ('class="brand" href="/"', 'class="brand" href="index.html"', 1),
        ('hidden>Offline</span>', 'hidden></span>', 1),
        (">Launch App<", ">Open the Demo<", 1),
        (">Start Asking Questions<", ">See Example Answers<", 1),
        ('<div class="hero">', f'<div class="hero">\n      <p class="demo-note">{NOTE}</p>', 1),
        ("saved on this computer. Open one to read the original PDF.", "used by the system. Open one to read it on emc.", 1),
        ("Every part runs on this computer.", "In the full system, every part runs on one laptop. This page only shows saved results.", 1),
        ("<script>\n", '<script src="demo.js"></script>\n<script>\n', 1),
    ])
    page("app.html", [
        ('href="/static/style.css?v=20261230f"', 'href="style.css"', 1),
        ('class="brand" href="/"', 'class="brand" href="index.html"', 1),
        ('hidden>Offline</span>', 'hidden></span>', 1),
        ("Choose a medicine on the left, then ask in English. Or try one of these:",
         "Choose one of these questions to see the answer the system gave:", 1),
        ('<div class="notice" id="notice"', f'<p class="notice demo-note">{NOTE}</p>\n        <div class="notice" id="notice"', 1),
        ("</svg>New Chat", "</svg>All Questions", 1),
        ('<form class="ask-box" id="form">', '<form class="ask-box" id="form" hidden>', 1),
        ('<script src="/static/app.js?v=20261230f"></script>', '<script src="demo.js"></script>\n<script src="app.js"></script>', 1),
    ])
    examples = "const EXAMPLES = " + json.dumps([[a["medicine"], a["question"]] for a in data["answers"]], indent=2) + ";"
    with open(os.path.join(STATIC, "app.js"), encoding="utf-8") as f:
        start, end = re.search(r"const EXAMPLES = \[.*?\n\];", f.read(), re.S).span()
    with open(os.path.join(STATIC, "app.js"), encoding="utf-8") as f:
        old_examples = f.read()[start:end]
    page("app.js", [
        (old_examples, examples, 1),
        ('"Open this page"', '"Open the leaflet on emc"', 1),
    ])

    with open(os.path.join(OUT, "demo.js"), "w", encoding="utf-8", newline="\n") as f:
        f.write("// Static demo: the three addresses of the local server are answered from saved results.\n"
                f"const DEMO = {json.dumps(data, ensure_ascii=False)};\n" + """
window.fetch = async (url, options) => {
  const json = x => new Response(JSON.stringify(x) + "\\n", { headers: { "Content-Type": "application/json" } });
  if (url === "/api/status") return json({ ready: true, offline: false });
  if (url === "/api/info") return json(DEMO.info);
  const q = JSON.parse(options.body).question;
  const result = DEMO.answers.find(a => a.question === q);
  return json(result ? { type: "result", result } : { type: "error", error: "This demo has no saved answer for that question." });
};
// The label next to the name says what this page is
new MutationObserver((_, o) => {
  const m = document.getElementById("mode");
  if (!m || m.hidden || m.textContent === "Demo") return;
  m.textContent = "Demo";
}).observe(document.documentElement, { subtree: true, childList: true, attributes: true, attributeFilter: ["hidden"] });
""")
    with open(os.path.join(OUT, "style.css"), "a", encoding="utf-8", newline="\n") as f:
        f.write("\n/* Demo only */\n.hero .demo-note { display: table; margin: 0 auto 22px; padding: 8px 16px; border-radius: 8px; font-size: 15px;\n"
                "  background: var(--warn-tint); color: var(--warn); border: 1px solid var(--warn-line); }\n"
                ".notice.demo-note { text-align: center; margin-top: 10px; }\n")
    open(os.path.join(OUT, ".nojekyll"), "w").close()
    print("Wrote", OUT, sorted(os.listdir(OUT)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--answers", action="store_true", help="ask the running interface again and save its answers")
    if p.parse_args().answers:
        save_answers()
    build()
