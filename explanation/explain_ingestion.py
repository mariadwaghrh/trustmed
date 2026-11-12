# D:\Trustmed\explanation\explain_ingestion.py
# =====================================================================
# Study tool for the team. It is not part of the system and nothing imports it.
# It shows what src/ingestion.py does to ONE leaflet, step by step, with the real
# output of each step. Nothing is saved; nothing in the corpus changes.
#
# Usage:
#   python explanation/explain_ingestion.py                    (paracetamol, the shortest leaflet)
#   python explanation/explain_ingestion.py warfarin           (any leaflet name from data/medical/raw)
#   python explanation/explain_ingestion.py warfarin --section 3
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

import pymupdf
import ingestion as ing

WRAP = 96


def title(n, text, func):
    print("\n" + "=" * WRAP)
    print(f" STEP {n}: {text}")
    print(f" (ingestion.py -> {func})")
    print("=" * WRAP)


def show(text, indent="   "):
    for line in textwrap.wrap(text, WRAP - len(indent)) or [""]:
        print(indent + line)


def main():
    ap = argparse.ArgumentParser(description="Show what ingestion.py does to one leaflet, step by step.")
    ap.add_argument("leaflet", nargs="?", default="paracetamol", help="file name without .pdf (default: paracetamol)")
    ap.add_argument("--section", type=int, default=3, help="which section's chunks to show in step 4 (default: 3)")
    args = ap.parse_args()

    raw_dir = ing.resolve_raw_data_dir()
    filename = args.leaflet if args.leaflet.endswith(".pdf") else args.leaflet + ".pdf"
    path = os.path.join(raw_dir, filename)
    if not os.path.exists(path):
        names = sorted(f[:-4] for f in os.listdir(raw_dir) if f.endswith(".pdf"))
        raise SystemExit(f"No {filename} in {raw_dir}. Choose one of: {', '.join(names)}")
    manifest = ing.load_manifest(raw_dir)
    medicine = filename.replace(".pdf", "").replace("_", " ").title()

    # ------------------------------------------------------------------
    title(1, "Read the PDF text in reading order", "extract_ordered_blocks")
    doc = pymupdf.open(path)
    print(f"   The PDF has {len(doc)} page(s). A PDF stores text as boxes with x/y positions, not in")
    print("   reading order. Leaflets are printed in columns, so the boxes are re-ordered: left column")
    print("   top to bottom, then the right column.")
    lines = ing.extract_ordered_blocks(path)
    print(f"\n   Result: {len(lines)} lines in reading order. The first 12:")
    for l in lines[:12]:
        print(f"     p{l['page']}  {l['text'][:85]}")

    # ------------------------------------------------------------------
    title(2, "Remove text that is not part of the leaflet", "clean_line, _artwork_filter, _mark_running_headers")
    state = ing.prepare_document(doc)
    dropped, running = [], []
    for page_blocks in state["blocks"]:
        for b in page_blocks:
            if b.get("running"):
                running.append(re.sub(r"\s+", " ", b["text"])[:60])
                continue
            for l in b["lines"]:
                if l["text"].strip() and not ing.clean_line(l["text"]):
                    dropped.append(l["text"].strip()[:60])
    print("   Print files contain printer marks, page numbers and repeated headers. These are dropped.")
    print(f"\n   Repeated headers/footers removed: {len(running)}" + (f"  e.g. {running[:3]}" if running else ""))
    print(f"   Single lines removed by clean_line: {len(dropped)}" + (f"  e.g. {dropped[:5]}" if dropped else ""))
    doc.close()

    # ------------------------------------------------------------------
    title(3, "Find the six section headings and drop the contents list", "find_section_headings")
    text, line_starts, line_pages = ing.build_document_text(lines)
    headings, toc_spans = ing.find_section_headings(text)
    print("   Every UK leaflet has the same six sections (1 What it is ... 6 Contents of the pack).")
    print("   The 'What is in this leaflet' list repeats those titles near the top; it is found and removed,")
    print("   so it is not mistaken for the real headings.\n")
    for s, e in toc_spans:
        toc_text = re.sub(r"\s+", " ", text[s:e])[:80]
        print(f"   Contents list removed: \"{toc_text}\"")
    print()
    for start, num in headings:
        page = ing.page_at(start, line_starts, line_pages)
        print(f"   Section {num} starts at character {start:6d} (page {page}): \"{text[start:start + 60].splitlines()[0]}\"")
    missing = [n for n in range(1, 7) if n not in {h[1] for h in headings}]
    print("\n   " + ("All six sections found." if not missing else f"Missing sections: {missing}"))

    # ------------------------------------------------------------------
    title(4, f"Cut a section into chunks (Section {args.section})", "chunk_section_text_cleanly")
    chunks, report, unassigned = ing.chunk_document(lines, medicine, filename, manifest)
    sec_name = f"Section {args.section}"
    sec_chunks = [c for c in chunks if c["section"] == sec_name]
    print(f"   Each chunk is at most {ing.CHUNK_SIZE} tokens. The next chunk starts {ing.CHUNK_SIZE - ing.CHUNK_OVERLAP} tokens later,")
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
    title(5, "Label every chunk", "chunk_document")
    print("   Each chunk keeps where it came from, so the guardrail can cite it later")
    print("   (medicine, section, page, revision date, licence number):\n")
    example = sec_chunks[0] if sec_chunks else chunks[0]
    for k in ("medicine", "filename", "section", "page", "page_end", "revision_date", "pl_number",
              "active_substance", "token_count"):
        print(f"     {k:16} {example.get(k)}")
    print(f"     {'content':16} {example['content'][:70]} ...")

    # ------------------------------------------------------------------
    title(6, "Write the check report", "run_full_ingestion -> ingestion_report.csv")
    print(f"   {medicine}: {report['chunks']} chunks in total | "
          + " ".join(f"S{n}={report[f'S{n}']}" for n in range(1, 7))
          + (f" | front page={report['front_page_chunks']}" if report["front_page_chunks"] else ""))
    print(f"   revision date: {report['revision_date']} (read from the {report['revision_source']})")
    print(f"   text before section 1 (logged, not indexed): {report['unassigned_chars']} characters")
    print(f"   warnings: {report['warnings']}")
    print("\n   This was a dry run: nothing was saved. To rebuild everything: python src/ingestion.py")


if __name__ == "__main__":
    main()
