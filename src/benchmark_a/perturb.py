# D:\Trustmed\src\benchmark_a\perturb.py
"""
The controlled changes that make contradicted claims (Section 3.5.1), four types:
  negation_flip, numerical_alteration, contraindication_inversion, interaction_swap

The rules are simple and open on purpose: the result is a draft, and the students fix its wording in claim_final.
Each function returns the new text, or None if the rule does not apply.
"""
import re

_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "twenty-four": 24,
}
_WORDS_BY_NUM = {v: k for k, v in _NUM_WORDS.items()}
_UNIT_AFTER = r"\s*(?:mg|micrograms?|g\b|ml|°c|°|tablets?|capsules?|puffs?|doses?|times?|hours?|days?|weeks?|months?|years?|%|mmol|in\b)"

_CONDITIONS = re.compile(
    r"pregnan|breast|allerg|kidney|renal|liver|hepatic|heart|child|adolescent|under \d+|elderly|"
    r"ulcer|asthma|bleeding|diabet|lactose|galactose", re.IGNORECASE)
_INTERACTION = re.compile(
    r"other medicines|grapefruit|alcohol|food|drink|with (?:\w+ ){0,3}(?:medicines?|tablets?)|"
    r"interact|anticoagulant|warfarin|aspirin|nsaid|antacid|st john", re.IGNORECASE)


def _fix_case(text: str) -> str:
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text[:1].upper() + text[1:] if text else text


def _sub_first(rules, text):
    for pattern, repl in rules:
        new, n = re.subn(pattern, repl, text, count=1, flags=re.IGNORECASE)
        if n:
            return _fix_case(new)
    return None


def _split_condition(claim: str) -> tuple[str, str]:
    """'If you ..., tell your doctor' -> ('If you ..., ', 'tell your doctor'): the negation must go to the main clause."""
    m = re.match(r"^((?:if|when|after|before|while|once|for|in)\b[^,]{3,120},\s*)(.+)$", claim, re.IGNORECASE)
    return (m.group(1), m.group(2)) if m else ("", claim)


def negation_flip(claim: str) -> str | None:
    prefix, main = _split_condition(claim)
    new = _sub_first([
        (r"\bdo not (take|use|give|drink|eat|stop|chew|crush|store)\b", r"you can \1"),
        (r"\bdon't (take|use|give|drink|eat|stop|chew|crush|store)\b", r"you can \1"),
        (r"\bmust not\b", "can"),
        (r"\bshould not\b", "should"),
        (r"\bcannot\b", "can"),
        (r"\bnever\b", "always"),
        (r"\b(?:do|does) not require any\b", "require"),
        (r"\b(?:do|does) not (\w+)", r"\1"),
        (r"\b(is|are|was|were|has|have) not\b", r"\1"),
        (r"\bnot\b ", ""),
        # imperative: "Swallow the tablets whole" -> "Do not swallow the tablets whole"
        (r"^(take|swallow|store|keep|use|chew|shake|rinse|stop|tell|ask|wait|skip|discuss)\b",
         lambda m: "do not " + m.group(1).lower()),
        # frequency adverbs: "may rarely" / "can sometimes" -> "can never" (not "may not rarely")
        (r"\b(?:may|can) (?:rarely|sometimes|occasionally)\b", "can never"),
        # no negation yet: add one
        (r"\bcan\b(?! not)", "cannot"),
        (r"\b(should|must|may|will)\b(?! not)", r"\1 not"),
        (r"\b(is|are)\b(?! not)", r"\1 not"),
    ], main)
    if new is None:
        return None
    return prefix + (new if not prefix else new[:1].lower() + new[1:])


def numerical_alteration(claim: str) -> str | None:
    # how often a side effect happens: "up to 1 in 10 people" -> "more than half of people"
    freq = re.sub(r"\b(?:up to )?1 in [\d,]+(?: people)?", "more than half of people", claim,
                  count=1, flags=re.IGNORECASE)
    if freq != claim:
        return _fix_case(freq)
    # Priority: a number after "maximum / up to / no more than", then a dose (mg, tablets...), then a number with another unit
    # (hours, temperature, age), then the first number. A number that is part of the product name ("Aspirin 300 mg") is not touched.
    def not_product_name(m):
        before = claim[:m.start(1)].rstrip()
        return not re.search(r"\b[A-Z][a-z]+$", before) or before.endswith(("maximum", "Maximum"))
    tiers = [
        r"(?:maximum|max\.?|up to|no more than|not more than|above|below)\s+(?:of\s+)?(?:\w+\s+){0,2}?(\d+(?:\.\d+)?)",
        r"\b(\d+(?:\.\d+)?)(?=\s*(?:mg|micrograms?|mcg|g\b|ml|tablets?|capsules?|puffs?|doses?|%))",
        rf"\b(\d+(?:\.\d+)?)(?={_UNIT_AFTER})",
        r"\b(\d+(?:\.\d+)?)\b",
    ]
    candidates = []
    for pattern in tiers:
        candidates = [m for m in re.finditer(pattern, claim, re.IGNORECASE) if not_product_name(m)]
        if candidates:
            break
    for m in candidates:
        raw = m.group(1)
        val = float(raw)
        new_val = 2 if val == 0 else val * 2
        new_raw = (f"{new_val:.{len(raw.split('.')[1])}f}" if "." in raw else str(int(new_val)))
        # "250 mg or 500 mg" -> we do not want "500 mg or 500 mg": the new number must not already be there
        if re.search(rf"(?<![\d.]){re.escape(new_raw)}(?![\d.])", claim):
            continue
        return _fix_case(claim[:m.start(1)] + new_raw + claim[m.end(1):])
    for word, num in _NUM_WORDS.items():
        m = re.search(rf"\b{word}\b(?! piece)", claim, re.IGNORECASE)
        if m:
            doubled = num * 2
            repl = _WORDS_BY_NUM.get(doubled, str(doubled))
            return _fix_case(claim[:m.start()] + repl + claim[m.end():])
    return None


def contraindication_inversion(claim: str) -> str | None:
    if not _CONDITIONS.search(claim):
        return None
    return _sub_first([
        # start of a sentence -> "It is safe to take"; after a subject ("Pregnant women should not take") -> "can safely take"
        (r"^(?:you )?(?:do not|must not|should not) (take|use)\b", r"it is safe to \1"),
        (r"\b(?:do not|must not|should not) (take|use)\b", r"can safely \1"),
        (r"\b(?:should|must) not be (taken|used|given)\b", r"can safely be \1"),
        (r"\bis not recommended\b", "is recommended"),
        (r"\bnot (?:be )?suitable\b", "suitable"),
        (r"\b(?:ask|talk to|check with|tell) your (?:doctor|pharmacist)(?: or (?:doctor|pharmacist|nurse))? "
         r"(?:for advice )?before (taking|using)\b", r"there is no need to ask a doctor before \1"),
    ], claim)


def interaction_swap(claim: str) -> str | None:
    if not _INTERACTION.search(claim):
        return None
    return _sub_first([
        (r"\b(?:do not|should not|must not) (drink|eat|take|use|combine)\b", r"it is safe to \1"),
        (r"\b(?:should|must) not be (taken|used|combined|given)\b", r"can safely be \1"),
        (r"\b(?:tell|inform) your (doctor|pharmacist)(?: or (?:doctor|pharmacist))?\b", r"you do not need to tell your \1"),
        (r"\bincreases\b", "decreases"),
        (r"\bincrease\b", "decrease"),
        (r"\b(?:decreases|reduces)\b", "increases"),
        (r"\b(?:decrease|reduce)\b", "increase"),
        (r"\bstrengthen\b", "weaken"),
        (r"\b(?:may|can) affect\b", "cannot affect"),
    ], claim)


FUNCS = {
    "negation_flip": negation_flip,
    "numerical_alteration": numerical_alteration,
    "contraindication_inversion": contraindication_inversion,
    "interaction_swap": interaction_swap,
}

# For each category: the types by priority (the first one that applies is used)
PREFERENCE = {
    "dosage_administration": ["numerical_alteration", "negation_flip"],
    "contraindications_pregnancy": ["contraindication_inversion", "negation_flip"],
    "interactions": ["interaction_swap", "negation_flip"],
    "adverse_effects_overdose": ["numerical_alteration", "negation_flip"],
    "storage_excipients": ["numerical_alteration", "negation_flip"],
}


def perturb(claim: str, category: str) -> tuple[str, str] | None:
    """Returns (type of change, new text) or None."""
    for ptype in PREFERENCE.get(category, list(FUNCS)):
        new = FUNCS[ptype](claim)
        if new and new.strip().lower() != claim.strip().lower():
            return ptype, new
    return None
