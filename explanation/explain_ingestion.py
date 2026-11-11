# D:\Trustmed\explanation\explain_ingestion.py
# =====================================================================
# Study tool for the team. It is not part of the system and nothing imports it.
# It shows what src/ingestion.py does to ONE leaflet, step by step, with the real
# output of each step. Nothing is saved; nothing in the corpus changes.
#
# Usage:
#   python explanation/explain_ingestion.py                    (paracetamol, the shortest leaflet)
#   python explanation/explain_ingestion.py warfarin           (any leaflet name from data/medical/raw)
#   python explanation/explain_ingestion.py warfarin --step 3  (one step only: easier to read)
#   python explanation/explain_ingestion.py warfarin --section 2   (which section's chunks step 5 shows)
#
# Leaflets worth trying:
#   paracetamol   the shortest, no special cases
#   warfarin      has a table                       (step 3)
#   fluoxetine    has an indexed front page         (step 6)
#   salbutamol    has inhaler instructions          (step 6)
#
# Read it next to src/ingestion.py: each step below names the function that does it.
# =====================================================================
import os
import re
import sys
import argparse
import textwrap

# The system's code lives in src/, one folder up from here.
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Hide library notices that look like errors but are not. The loudest one says a text is "longer
# than 512 tokens": ingestion counts the tokens of a whole section before cutting it, which is fine.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

import pymupdf
import ingestion as ing

WRAP = 96
STEPS = {
    1: "Read the PDF text in reading order",
    2: "Remove text that is not part of the leaflet",
    3: "Tables: read row by row, not column by column",
    4: "Find the six section headings and drop the contents list",
    5: "Cut each section into chunks",
    6: "Parts outside the six sections (front page, device instructions)",
    7: "Label every chunk",
    8: "Write the check report",
}


def title(n, func):
    print("\n" + "=" * WRAP)
    print(f" STEP {n} of {len(STEPS)}: {STEPS[n]}")
    print(f" (src/ingestion.py -> {func})")
    print("=" * WRAP)


def show(text, indent="   "):
    for line in textwrap.wrap(text, WRAP - len(indent)) or [""]:
        print(indent + line)


def one_line(text, n):
    return re.sub(r"\s+", " ", text).strip()[:n]


def main():
    ap = argparse.ArgumentParser(description="Show what ingestion.py does to one leaflet, step by step.")
    ap.add_argument("leaflet", nargs="?", default="paracetamol", help="file name without .pdf (default: paracetamol)")
    ap.add_argument("--step", type=int, choices=sorted(STEPS), help="show only this step (default: all of them)")
    ap.add_argument("--section", type=int, default=3, help="which section's chunks to show in step 5 (default: 3)")
    args = ap.parse_args()

    raw_dir = ing.resolve_raw_data_dir()
    filename = args.leaflet if args.leaflet.endswith(".pdf") else args.leaflet + ".pdf"
    path = os.path.join(raw_dir, filename)
    if not os.path.exists(path):
        names = sorted(f[:-4] for f in os.listdir(raw_dir) if f.endswith(".pdf"))
        raise SystemExit(f"No {filename} in {raw_dir}. Choose one of: {', '.join(names)}")
    manifest = ing.load_manifest(raw_dir)
    medicine = filename.replace(".pdf", "").replace("_", " ").title()

    # Run the real ingestion functions once, in the same order ingestion.py does. The steps below only print.
    lines = ing.extract_ordered_blocks(path)
    tables = list(ing.LAST_TABLES)                     # [(page, kind, rows)], filled by extract_ordered_blocks
    text, line_starts, line_pages = ing.build_document_text(lines)
    headings, toc_spans = ing.find_section_headings(text)
    chunks, report, unassigned = ing.chunk_document(lines, medicine, filename, manifest)

    def want(n):
        return args.step is None or args.step == n

    # ------------------------------------------------------------------
    if want(1):
        title(1, "extract_ordered_blocks")
        doc = pymupdf.open(path)
        print(f"   The PDF has {len(doc)} page(s). A PDF stores text as boxes with x/y positions, not in")
        print("   reading order. Leaflets are printed in columns, so the boxes are re-ordered: left column")
        print("   top to bottom, then the right column.")
        doc.close()
        print(f"\n   Result: {len(lines)} lines in reading order. The first 12:")
        for l in lines[:12]:
            print(f"     p{l['page']}  {l['text'][:85]}")

    # ------------------------------------------------------------------
    if want(2):
        title(2, "clean_line, _artwork_filter, _mark_running_headers")
        doc = pymupdf.open(path)
        state = ing.prepare_document(doc)
        dropped, running = [], []
        for page_blocks in state["blocks"]:
            for b in page_blocks:
                if b.get("running"):
                    running.append(one_line(b["text"], 60))
                    continue
                for l in b["lines"]:
                    if l["text"].strip() and not ing.clean_line(l["text"]):
                        dropped.append(l["text"].strip()[:60])
        doc.close()
        print("   Print files contain printer marks, page numbers and repeated headers. These are dropped,")
        print("   because they are not medical text and would pollute the chunks.")
        print(f"\n   Repeated headers/footers removed: {len(running)}" + (f"  e.g. {running[:3]}" if running else ""))
        print(f"   Single lines removed by clean_line: {len(dropped)}" + (f"  e.g. {dropped[:5]}" if dropped else ""))

    # ------------------------------------------------------------------
    if want(3):
        title(3, "_linearise_tables (called inside step 1)")
        print("   The problem: a PDF often stores a table column by column. Read that way, a food name ends")
        print("   up far from the advice that belongs to it, and a chunk can no longer answer a question.")
        print("   The fix: find the table, read it row by row, and write every row as one line:")
        print("   \"header: cell | header: cell\". Each row then carries its own column headers.")
        data_pages = sorted({page for page, kind, n in tables if kind == "data"})
        layout = [(page, n) for page, kind, n in tables if kind == "layout"]
        if not tables:
            print(f"\n   {medicine} has no tables, so this step changed nothing.")
            print("   To see it work: python explanation/explain_ingestion.py warfarin --step 3")
        doc = pymupdf.open(path)
        for page_no in data_pages:
            page = doc[page_no - 1]
            W, H = page.rect.width, page.rect.height
            raw = []
            for t in page.find_tables().tables:
                x0, y0, x1, y1 = t.bbox
                if t.col_count >= 2 and (x1 - x0) * (y1 - y0) <= 0.5 * W * H:
                    raw = [l.strip() for l in page.get_text("text", clip=t.bbox).splitlines() if l.strip()]
                    break
            rows = [l["text"] for l in lines if l["page"] == page_no and " | " in l["text"]]
            print(f"\n   Page {page_no}: a data table, {len(rows)} row(s).")
            print("\n   BEFORE (the order the PDF stores the table in):")
            for r in raw[:8]:
                print(f"     {r[:88]}")
            print("\n   AFTER (what ingestion keeps: one line per row, headers repeated):")
            for r in rows[:3]:
                show(r, "     ")
                print()
        doc.close()
        if layout:
            pages = ", ".join(f"p{p}" for p, n in layout)
            print(f"\n   Layout tables (boxes used only to arrange text, like inhaler steps): {len(layout)} on {pages}.")
            print("   These have no headers, so they are read box by box, left to right.")

    # ------------------------------------------------------------------
    if want(4):
        title(4, "find_section_headings")
        print("   Every UK leaflet has the same six sections (1 What it is ... 6 Contents of the pack).")
        print("   The 'What is in this leaflet' list repeats those titles near the top; it is found and removed,")
        print("   so it is not mistaken for the real headings.\n")
        for s, e in toc_spans:
            print(f"   Contents list removed: \"{one_line(text[s:e], 80)}\"")
        print()
        for start, num in headings:
            page = ing.page_at(start, line_starts, line_pages)
            print(f"   Section {num} starts at character {start:6d} (page {page}): \"{text[start:start + 60].splitlines()[0]}\"")
        missing = [n for n in range(1, 7) if n not in {h[1] for h in headings}]
        print("\n   " + ("All six sections found." if not missing else f"Missing sections: {missing}"))

    # ------------------------------------------------------------------
    sec_name = f"Section {args.section}"
    sec_chunks = [c for c in chunks if c["section"] == sec_name]
    if want(5):
        title(5, "chunk_section_text_cleanly")
        print(f"   Each chunk is at most about {ing.CHUNK_SIZE} tokens. The next chunk starts {ing.CHUNK_SIZE - ing.CHUNK_OVERLAP} tokens later,")
        print(f"   so neighbouring chunks share about {ing.CHUNK_OVERLAP} tokens: a sentence cut at the edge of one")
        print("   chunk is still whole in the next. Chunks never cross a section heading.\n")
        print(f"   {sec_name} gave {len(sec_chunks)} chunk(s):")
        for i, c in enumerate(sec_chunks, 1):
            print(f"\n   chunk {i}: {c['token_count']} tokens, page {c['page']}-{c['page_end']}")
            show("starts: " + c["content"][:150] + " ...", "     ")
            show("ends:   ... " + c["content"][-110:], "     ")
        if len(sec_chunks) >= 2:
            a, b = sec_chunks[0]["content"], sec_chunks[1]["content"]
            overlap = next((b[:n] for n in range(min(len(a), len(b)), 20, -1) if a.endswith(b[:n])), "")
            if overlap:
                print("\n   The overlap (end of chunk 1 = start of chunk 2):")
                show(f"\"{overlap[:220]}\"", "     ")

    # ------------------------------------------------------------------
    if want(6):
        title(6, "chunk_document")
        front = [c for c in chunks if c["section"] == "Front page"]
        ifu = [c for c in chunks if c["section"] == ing.IFU_SECTION]
        print("   Two kinds of text sit outside sections 1-6. Each has its own rule.\n")
        print(f"   a) Text BEFORE section 1: {len(unassigned)} characters. It starts:")
        show(f"\"{unassigned[:170]} ...\"", "      ")
        if front:
            print(f"\n      Here it says something sections 1-6 do not, so the manifest marks this leaflet")
            print(f"      front_matter = index and it is indexed as the section \"Front page\": {len(front)} chunk(s).")
            show("first one: " + front[0]["content"][:150] + " ...", "      ")
        else:
            print("\n      Here it only repeats the standard introduction, so it is NOT indexed. It is saved in")
            print("      unassigned_text.json so a person can check that nothing important was left out.")
            print("      To see an indexed front page: python explanation/explain_ingestion.py fluoxetine --step 6")
        print("\n   b) Device instructions AFTER section 6 (how to use an inhaler, for example):")
        if ifu:
            print(f"      Found. They become a section of their own, \"{ing.IFU_SECTION}\": {len(ifu)} chunk(s).")
            show("first one: " + ifu[0]["content"][:150] + " ...", "      ")
        else:
            print(f"      {medicine} has none.")
            print("      To see them: python explanation/explain_ingestion.py salbutamol --step 6")

    # ------------------------------------------------------------------
    if want(7):
        title(7, "chunk_document")
        print("   Each chunk keeps where it came from, so an answer can cite it later")
        print("   (medicine, section, page, revision date, licence number):\n")
        example = sec_chunks[0] if sec_chunks else chunks[0]
        for k in ("medicine", "filename", "section", "page", "page_end", "revision_date", "pl_number",
                  "active_substance", "token_count"):
            print(f"     {k:16} {example.get(k)}")
        print(f"     {'content':16} {example['content'][:70]} ...")

    # ------------------------------------------------------------------
    if want(8):
        title(8, "run_full_ingestion -> ingestion_report.csv")
        print("   One row per leaflet. A person reads this file to see that nothing went wrong:\n")
        print(f"   {medicine}: {report['chunks']} chunks in total | "
              + " ".join(f"S{n}={report[f'S{n}']}" for n in range(1, 7))
              + (f" | front page={report['front_page_chunks']}" if report["front_page_chunks"] else "")
              + (f" | instructions={report['ifu_chunks']}" if report["ifu_chunks"] else ""))
        print(f"   tables read row by row: {report['tables_read_by_row']}")
        print(f"   revision date: {report['revision_date']} (read from the {report['revision_source']})")
        print(f"   text before section 1: {report['unassigned_chars']} characters")
        print(f"   warnings: {report['warnings']}")

    if args.step is None:
        print("\n" + "=" * WRAP)
        print(" THE WHOLE INGESTION IN 8 LINES")
        print("=" * WRAP)
        for n, name in STEPS.items():
            print(f"   {n}. {name}")
    print("\n   This was a dry run: nothing was saved. To rebuild everything: python src/ingestion.py")


if __name__ == "__main__":
    main()
