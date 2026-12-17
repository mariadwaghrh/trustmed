# D:\Trustmed\src\benchmark_a\common.py
"""
Shared definitions for building Benchmark A (Section 3.5.1 + Table 3.3).

The steps (each one is its own script, with manual work for the students in between):
  1. select_evidence.py   -> drafting_sheet.csv      (the students write the claims)
  2. build_candidates.py  -> candidates.csv          (the students review and choose)
  3. make_sheets.py       -> annotation sheets       (each item is labelled by two students)
  4. agreement.py         -> kappa + adjudication + benchmark_a_final.csv
  5. split.py             -> benchmark_a_split.csv   (by leaflet, same sides as Benchmark B + 5 folds)
"""
import csv
import json
import os
import re
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from helpers.config import settings
except ImportError:
    from src.helpers.config import settings

SEED = 42
BENCH_DIR = os.path.join(settings.BASE_DIR, "data", "benchmarks", "benchmark_a")
CHUNKS_PATH = os.path.join(settings.PROCESSED_DIR, "trustmed_leaflets_chunks.json")

ANNOTATORS = ["maria", "hala", "leen"]
LABELS = ["supported", "contradicted", "insufficient"]
EXCLUDE = "exclude"  # the answer cannot be decided from the passage alone (Section 3.5.4)
LABEL_ALIASES = {
    "s": "supported", "supported": "supported", "entailment": "supported",
    "c": "contradicted", "contradicted": "contradicted", "contradiction": "contradicted",
    "i": "insufficient", "n": "insufficient", "insufficient": "insufficient",
    "insufficiently supported": "insufficient", "neutral": "insufficient",
    "x": EXCLUDE, "exclude": EXCLUDE,
}

# Table 3.3: (supported, contradicted, insufficient) for each clinical category
QUOTAS = {
    "dosage_administration":       (25, 25, 20),
    "contraindications_pregnancy": (25, 25, 20),
    "interactions":                (20, 20, 20),
    "adverse_effects_overdose":    (15, 15, 20),
    "storage_excipients":          (15, 15, 20),
}
CATEGORY_TITLES = {
    "dosage_administration": "Dosage limits and administration",
    "contraindications_pregnancy": "Contraindications and pregnancy warnings",
    "interactions": "Drug and food interactions",
    "adverse_effects_overdose": "Adverse effects and overdose",
    "storage_excipients": "Storage conditions and excipients",
}

# contradicted: 50 to 70% from controlled changes, the rest natural errors from the model's answers (§3.5.1)
PERTURBED_SHARE = 0.60
PERTURBATION_TYPES = [
    "negation_flip", "numerical_alteration",
    "contraindication_inversion", "interaction_swap",
]
# insufficient: cases about a different medicine must stay a minority (§3.5.1)
MAX_ENTITY_MISMATCH_SHARE = 0.10

# Sentence categories: (allowed sections, regex). The order matters: the first category that fits takes the sentence.
CATEGORY_RULES = [
    # allergy sentences ("allergic to ... other ingredients") go to contraindications, not to storage
    ("storage_excipients", {"Section 5", "Section 6", "Section 2"},
     r"^(?!.*\ballergic\b).*\b(store|storage|keep (?:this|it|the)|below \d+|°c|temperature|moisture|light|"
     r"original (?:package|container|bottle)|contains? (?:lactose|sodium|sucrose|"
     r"aspartame|glucose|benzyl alcohol|soya|peanut)|the active substance|the other ingredients|excipient|"
     r"each (?:film[- ]coated )?(?:tablet|capsule) contains)"),
    ("interactions", {"Section 2"},
     r"\b(other medicines|grapefruit|alcohol|food(?:,| and) drink|with food|interact|"
     r"(?:taking|take|used) (?:\w+ ){0,4}with)"),
    ("contraindications_pregnancy", {"Section 2", "Front page"},
     r"\b(do not (?:take|use)|must not|should not (?:take|be (?:taken|used))|pregnan|breast-?feed|"
     r"allergic|not (?:be )?(?:recommended|suitable))"),
    ("adverse_effects_overdose", {"Section 4", "Section 3"},
     r"\b(side effects?|very common|common|uncommon|rare|not known|may affect up to|overdose|"
     r"(?:more|too much) .{0,40}than you should|seek (?:immediate )?medical|stop taking)"),
    ("dosage_administration", {"Section 3", "Instructions for use"},
     r"\b(dose|tablets?|capsules?|puffs?|inhal|swallow|maximum|mg\b|micrograms?|times a day|"
     r"each day|a day|every \d|hours?|with (?:a glass of )?water|forget|missed)"),
]
CATEGORY_RULES = [(c, s, re.compile(p, re.IGNORECASE)) for c, s, p in CATEGORY_RULES]


def load_chunks() -> list[dict]:
    """Returns the chunks with a fixed chunk_id: <file name>-<position of the chunk in the leaflet>."""
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)
    counters = {}
    for c in chunks:
        stem = os.path.splitext(c["filename"])[0]
        n = counters.get(stem, 0)
        counters[stem] = n + 1
        c["chunk_id"] = f"{stem}-{n:03d}"
    return chunks


def split_sentences(text: str) -> list[str]:
    """Simple sentence splitting; drops the first piece if the chunk starts mid-sentence, and the last one if it is cut off."""
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z•(])|\s*•\s*", text)
    parts = [p.strip() for p in parts if p and p.strip()]
    if parts and parts[0][:1].islower():
        parts = parts[1:]
    if parts and not re.search(r"[.!?)]$", parts[-1]):
        parts = parts[:-1]
    return [p for p in parts if 6 <= len(p.split()) <= 60]


# General sentences found in every leaflet, with no information about the medicine itself
BOILERPLATE = re.compile(
    r"like all medicines|if you have any further questions|ask your doctor or pharmacist if you are not sure"
    r"|reporting of side effects|report(?:ing)? side effects|yellow ?card|mhra\.gov"
    r"|^\W*(?:very )?(?:common|uncommon|rare|very rare|not known)\b[^.]{0,40}\bpeople\)?\W*:?\W*$"
    r"|this leaflet|keep this leaflet|expiry date refers to|out of the sight and reach of children"
    r"|tell your doctor or pharmacist if you are taking,? (?:or )?have recently taken"
    r"|the following side effects were seen|may affect the way the following medicines work"
    r"|always take this medicine exactly|recommended doses? (?:is|are) given below|keep this card"
    r"|essentially .sodium-free",
    re.IGNORECASE,
)


def categorize(sentence: str, section: str) -> str | None:
    if BOILERPLATE.search(sentence):
        return None
    for cat, sections, rx in CATEGORY_RULES:
        if section in sections and rx.search(sentence):
            return cat
    return None


def normalize_label(value: str) -> str | None:
    if value is None:
        return None
    v = str(value).strip().lower()
    return LABEL_ALIASES.get(v) if v else None


def read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str, rows: list[dict], fieldnames: list[str]) -> None:
    """UTF-8 with a BOM, so Excel opens it correctly."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def bench_dir_arg(parser):
    parser.add_argument("--dir", default=BENCH_DIR,
                        help="folder of the Benchmark A files (default data/benchmarks/benchmark_a)")
    return parser
