# D:\Trustmed\src\ui\leaflet_page.py
"""
The leaflet page behind a citation, as a picture with the cited passage coloured.

The passage is a chunk of the leaflet text, so its words are found on the PDF page in the same order. The words of
the page and of the passage are compared in order (difflib), and every run of at least MIN_RUN words in a row that
is the same on both is coloured. Short runs are left out: one common word ("the", "your") is not a match.
A chunk can start on one page and end on a later one (page_end in the chunk file), so every page it covers is shown.
Nothing is decided here: the picture only shows where the passage the guardrail used is in the original leaflet.
"""
import base64
import re
from difflib import SequenceMatcher

import pymupdf

MIN_RUN = 4
ZOOM = 1.6                      # about 115 dpi: sharp enough to read, small enough to send quickly
COLOUR = (1.0, 0.85, 0.2)       # yellow, like a highlighter pen: the passage
CLAIM_COLOUR = (1.0, 0.55, 0.0)  # orange, inside the yellow: the words of the claim itself
CLAIM_RUN = 3
WORD = re.compile(r"[a-z0-9]+")


def tokens(text):
    return WORD.findall(text.lower())


def page_words(page):
    """The words of a page in reading order, each with the rectangle it sits in."""
    out = []
    for x0, y0, x1, y1, w, *_ in page.get_text("words", sort=True):
        for t in tokens(w):
            out.append((t, pymupdf.Rect(x0, y0, x1, y1)))
    return out


def matches(words, want, min_run):
    """The positions of the words of 'want' found in order among the page words (runs of min_run or more)."""
    sm = SequenceMatcher(None, [w for w, _ in words], want, autojunk=False)
    return [i for a, _, n in sm.get_matching_blocks() if n >= min_run for i in range(a, a + n)]


def picture(page, rects, claim_rects):
    for r in rects:
        page.draw_rect(r, color=None, fill=COLOUR, fill_opacity=0.45, overlay=True)
    for r in claim_rects:
        page.draw_rect(r, color=None, fill=CLAIM_COLOUR, fill_opacity=0.45, overlay=True)
    png = page.get_pixmap(matrix=pymupdf.Matrix(ZOOM, ZOOM)).tobytes("png")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def render(pdf_path, page_no, page_end, passage, claim=""):
    """
    The pages the passage covers (page_no to page_end, counted from 1 as in the chunk file), with the passage
    coloured yellow and the words of the claim orange (only inside the passage). Returns a list of
    {page, image, found, top}: top is where the first coloured word is, as a share of the page height.
    """
    want, said = tokens(passage), tokens(claim)
    out = []
    with pymupdf.open(pdf_path) as doc:
        if not 1 <= page_no <= page_end <= doc.page_count:
            raise ValueError("That page is not in the leaflet.")
        for no in range(page_no, page_end + 1):
            page = doc[no - 1]
            words = page_words(page)
            hit = matches(words, want, MIN_RUN)
            inside = [words[i] for i in hit]
            rects = [r for _, r in inside]
            claim_rects = [inside[i][1] for i in matches(inside, said, CLAIM_RUN)] if said else []
            first = claim_rects or rects
            top = min(r.y0 for r in first) / page.rect.height if first else None
            out.append({"page": no, "image": picture(page, rects, claim_rects), "found": bool(rects),
                        "top": round(top, 3) if top is not None else None})
    return out
