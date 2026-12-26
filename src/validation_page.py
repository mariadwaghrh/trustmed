# D:\Trustmed\src\validation_page.py
"""
An easier way to fill the manual page check (src/validation_sheet.py): one HTML page that shows, for every row of
docs/validation/manual_check_new_leaflets.xlsx, the PDF page as a picture next to the text the system took from
it. The words of each piece are coloured on the picture (one colour per piece), so nothing has to be searched\nor copied, and text that no piece took stays white.
The checker still decides every y / n by eye.

  python src/validation_page.py                     # -> docs/validation/manual_check_page.html (open it in a browser)
  python src/validation_page.py --from answers.json # the file saved by the page -> the yellow cells of the sheet
  python src/validation_sheet.py --back             # then as before

The page keeps the answers in the browser while it is open and saves them with the "Save answers" button.
It contains leaflet pages, so it stays out of git (.gitignore). Needs pymupdf and openpyxl.
"""
import argparse
import base64
import difflib
import html
import json
import os
import re
import sys

import pymupdf
from openpyxl import load_workbook

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "medical", "raw")
SHEET = os.path.join(ROOT, "docs", "validation", "manual_check_new_leaflets.xlsx")
OUT = os.path.join(ROOT, "docs", "validation", "manual_check_page.html")
LABELS = {"E25": "A/s:", "E26": "Ref Ver"}   # the print labels the two open entries ask about

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def rows():
    ws = load_workbook(SHEET)["Pages"]
    for i, r in enumerate(ws.iter_rows(min_row=2, values_only=True), 2):
        if r[0]:
            yield i, r


# 20 clearly different colours, so no two pieces of a page share one (the busiest page has 20 pieces)
CSS_COLOURS = ["#ffe119", "#4fa3ff", "#3cd44b", "#ff8fd0", "#ff9f40", "#b388ff", "#46e0d8", "#ff6b6b",
               "#bcf60c", "#c9a27e", "#7d8cff", "#ffd8b1", "#aaffc3", "#e6beff", "#f0e68c", "#9ad0f5",
               "#ff4fa0", "#a0e7a0", "#ffb84d", "#d0d0d0"]
COLOURS = [tuple(int(c[k:k + 2], 16) / 255 for k in (1, 3, 5)) for c in CSS_COLOURS]


def tokens(text):
    return [t for t in re.sub(r"[^0-9a-z]+", " ", text.lower()).split() if t]


def mark(page, pieces):
    """Colours on the page every word that a piece shares with it, in runs of 5 or more words, one colour
    per piece. Text left white was not taken from this page by any piece that starts on it."""
    words = [w for w in page.get_text("words", sort=True) if tokens(w[4])]
    page_tok = [" ".join(tokens(w[4])) for w in words]
    badges, owner = [], {}
    for i, text in enumerate(pieces):
        sm = difflib.SequenceMatcher(None, page_tok, [" ".join(tokens(t)) for t in text.split() if tokens(t)],
                                     autojunk=False)
        blocks = sorted((a, size) for a, b, size in sm.get_matching_blocks() if size >= 5)
        if not blocks:
            continue
        # the red number goes where the longest match and its close neighbours start, so that a stray match far
        # away (e.g. the "What is in this leaflet" list repeats the section titles) does not move it
        best = max(range(len(blocks)), key=lambda j: blocks[j][1])
        keep = [blocks[best]]
        for j in range(best - 1, -1, -1):
            if keep[0][0] - (blocks[j][0] + blocks[j][1]) > 15:
                break
            keep.insert(0, blocks[j])
        for j in range(best + 1, len(blocks)):
            if blocks[j][0] - (keep[-1][0] + keep[-1][1]) > 15:
                break
            keep.append(blocks[j])
        for a, size in blocks:
            for j in range(a, a + size):
                owner.setdefault(j, i)   # where two pieces overlap, the word keeps the colour of the first one
        badges.append((i + 1, pymupdf.Rect(words[keep[0][0]][:4])))
    for i in range(len(pieces)):
        rects = [pymupdf.Rect(words[j][:4]) for j, o in sorted(owner.items()) if o == i]
        if rects:
            annot = page.add_highlight_annot(rects)
            annot.set_colors(stroke=COLOURS[i])
            annot.update()
    for n, r in badges:   # a red number where each piece starts, so the order can be followed on the picture
        h = max(r.height, 9)
        box = pymupdf.Rect(r.x0 - h * 1.9, r.y0 - 1, r.x0 - 1, r.y1 + 1)
        page.draw_rect(box, color=(0.8, 0, 0), fill=(0.8, 0, 0), overlay=True)
        page.insert_text((box.x0 + 1.5, box.y1 - h * 0.2), str(n), fontsize=h * 0.85, fontname="hebo",
                         color=(1, 1, 1), overlay=True)


def picture(pdf, page_no, pieces, label=None):
    doc = pymupdf.open(os.path.join(RAW, pdf))
    page = doc[page_no - 1]
    if label:
        page.add_highlight_annot(page.search_for(label))
    else:
        mark(page, pieces)
    dpi = 110 if page.rect.width < 700 else 170   # the big two-page leaflets need more detail when zoomed
    png = page.get_pixmap(dpi=dpi, annots=True).tobytes("jpg", jpg_quality=70)
    doc.close()
    return base64.b64encode(png).decode()


def label_page(pdf, label):
    doc = pymupdf.open(os.path.join(RAW, pdf))
    for i, page in enumerate(doc, 1):
        if page.search_for(label):
            doc.close()
            return i
    doc.close()
    return 1


def make():
    cards = []
    for row, r in rows():
        pdf, emc, page_no, text = r[0], r[1], r[2], r[3] or ""
        if emc in LABELS:
            page_no = label_page(pdf, LABELS[emc])
            pieces, kind = [text], "label"
        else:
            page_no = int(page_no)
            pieces = [p for p in text.split("\n\n") if p.strip()]
            kind = "page"
        img = picture(pdf, page_no, [re.sub(r"^\[Section \d\]\s*", "", p) for p in pieces],
                      LABELS[emc] if kind == "label" else None)
        assert len(pieces) <= len(CSS_COLOURS), (pdf, page_no, len(pieces))
        body = "".join(f'<p style="background:{CSS_COLOURS[i - 1] if kind == "page" else "#ffe119"}55;'
                       f'border-left:14px solid {CSS_COLOURS[i - 1] if kind == "page" else "#ffe119"}">'
                       f'<b class=num>{i}</b> {html.escape(p)}</p>' for i, p in enumerate(pieces, 1))
        title = f"{html.escape(pdf)} - page {page_no}" + (f" ({emc})" if kind == "label" else "")
        cards.append({"row": row, "kind": kind, "title": title, "img": img, "body": body})
    data = json.dumps([{k: c[k] for k in ("row", "kind")} for c in cards])
    parts = []
    for n, c in enumerate(cards):
        if c["kind"] == "page":
            q = ("<div class=q><span>order OK?</span>" + buttons(n, "order") + "</div>"
                 "<div class=q><span>section OK?</span>" + buttons(n, "section") + "</div>")
        else:
            q = "<div class=q><span>only print text?</span>" + buttons(n, "order") + "</div>"
        parts.append(f"""<section id=c{n}><h2>{n + 1} / {len(cards)} &nbsp; {c['title']}</h2>
<div class=two><div class=pic><img src="data:image/jpeg;base64,{c['img']}" title="click to zoom"></div>
<div class=txt><div class=ask>{q}<input class=note data-n={n} placeholder="note (only if something is strange or missing)"></div>
{c['body']}</div></div></section>""")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__CARDS__", "\n".join(parts)).replace("__DATA__", data))
    print(f"📄 {OUT}: {len(cards)} rows")


def buttons(n, field):
    return "".join(f'<button data-n={n} data-f={field} data-v={v}>{v}</button>' for v in ("y", "n"))


def from_answers(path):
    ans = json.load(open(path, encoding="utf-8"))
    wb = load_workbook(SHEET)
    ws = wb["Pages"]
    filled = 0
    for a in ans:
        r = int(a["row"])
        if a.get("order"):
            ws.cell(row=r, column=5, value=a["order"]); filled += 1
        if a.get("section"):
            ws.cell(row=r, column=6, value=a["section"])
        if a.get("note"):
            ws.cell(row=r, column=7, value=a["note"])
    wb.save(SHEET)
    print(f"📥 {filled} rows written to {SHEET}")


PAGE = """<!doctype html><html><head><meta charset=utf-8><title>Manual page check</title><style>
body{font-family:Arial,sans-serif;margin:0;background:#f4f4f4}
header{position:sticky;top:0;background:#fff;border-bottom:2px solid #c00;padding:10px 20px;z-index:2;display:flex;gap:20px;align-items:center}
header b{font-size:18px} #left{color:#c00}
section{background:#fff;margin:16px 20px;padding:12px 16px;border-radius:8px}
section.done{border-left:8px solid #2a2}
h2{font-size:16px;margin:4px 0 10px}
.two{display:flex;gap:16px;align-items:flex-start}
.pic{width:55%;position:sticky;top:90px;max-height:calc(100vh - 110px);overflow:auto;border:1px solid #ccc}
.pic img{width:100%;display:block;cursor:zoom-in}.pic.zoom img{width:250%;cursor:zoom-out}
.ask{background:#fff7d6;border:1px solid #e6c200;border-radius:6px;padding:4px 10px;margin-bottom:10px}
.txt{flex:1;font-size:14px;line-height:1.45}
.txt p{border:1px solid #ddd;padding:6px;margin:0 0 8px}
.num{background:#c00;color:#fff;padding:0 6px;border-radius:4px;margin-right:4px}
.q{margin:10px 0}.q span{display:inline-block;width:130px;font-weight:bold}
button{font-size:16px;width:60px;padding:6px;margin-right:6px;border:1px solid #999;background:#fff;cursor:pointer;border-radius:6px}
button.on[data-v=y]{background:#2a2;color:#fff}button.on[data-v=n]{background:#c00;color:#fff}
.note{width:100%;padding:6px;font-size:14px;margin-top:6px}
#save{font-size:16px;padding:8px 18px;background:#c00;color:#fff;border:0;border-radius:6px;cursor:pointer;width:auto}
</style></head><body>
<header><b>Manual page check</b><span>Every piece has its own colour, the same on the picture and on the right. Red number = where it starts. Click the picture to zoom. White at the very top = the end of a piece from the page before: normal. White in the middle: write it in the note.</span>
<span id=left></span><button id=save>Save answers</button></header>
__CARDS__
<script>
const D=__DATA__, KEY="trustmed_manual_check";
let A=JSON.parse(localStorage.getItem(KEY)||"null")||D.map(d=>({row:d.row,order:"",section:"",note:""}));
function show(){let left=0;D.forEach((d,n)=>{const a=A[n],ok=a.order&&(d.kind=="label"||a.section);
 if(!ok)left++;document.getElementById("c"+n).classList.toggle("done",!!ok);
 document.querySelectorAll(`#c${n} button`).forEach(b=>b.classList.toggle("on",a[b.dataset.f]==b.dataset.v));
 document.querySelector(`#c${n} .note`).value=a.note;});
 document.getElementById("left").textContent=left?left+" rows left":"All rows done - press Save answers";
 localStorage.setItem(KEY,JSON.stringify(A));}
document.querySelectorAll(".pic").forEach(d=>d.onclick=()=>d.classList.toggle("zoom"));
document.querySelectorAll("section button").forEach(b=>b.onclick=()=>{A[b.dataset.n][b.dataset.f]=b.dataset.v;show();});
document.querySelectorAll(".note").forEach(i=>i.oninput=()=>{A[i.dataset.n].note=i.value;localStorage.setItem(KEY,JSON.stringify(A));});
document.getElementById("save").onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify(A,null,1)],{type:"application/json"}));
 const a=document.createElement("a");a.href=u;a.download="manual_check_answers.json";a.click();};
show();
</script></body></html>"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="answers", help="the answers file saved by the page")
    a = ap.parse_args()
    from_answers(a.answers) if a.answers else make()
