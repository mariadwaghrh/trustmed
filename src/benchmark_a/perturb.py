# D:\Trustmed\src\benchmark_a\perturb.py
"""
التعديلات المتحكم فيها لبناء claims متناقضة (Section 3.5.1)، أربع أنواع:
  negation_flip, numerical_alteration, contraindication_inversion, interaction_swap

القواعد بسيطة ومكشوفة عن قصد: الناتج "مسودة" والطلاب بيصلّحوا صياغته بـ claim_final.
كل دالة بترجع النص الجديد أو None إذا القاعدة ما بتنطبق.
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


def negation_flip(claim: str) -> str | None:
    return _sub_first([
        (r"\bdo not (take|use|give|drink|eat|stop|chew|crush)\b", r"you can \1"),
        (r"\bdon't (take|use|give|drink|eat|stop|chew|crush)\b", r"you can \1"),
        (r"\bmust not\b", "can"),
        (r"\bshould not\b", "should"),
        (r"\bcannot\b", "can"),
        (r"\bnever\b", "always"),
        (r"\b(is|are|was|were|does|do|has|have) not\b", r"\1"),
        (r"\bnot\b ", ""),
        # جملة أمر: "Swallow the tablets whole" -> "Do not swallow the tablets whole"
        (r"^(take|swallow|store|keep|use|chew|shake|rinse|stop|tell|ask)\b", r"do not \1"),
        # ما في نفي: نضيف واحد
        (r"\b(should|must|can|may|will)\b(?! not)", r"\1 not"),
        (r"\b(is|are)\b(?! not)", r"\1 not"),
    ], claim)


def numerical_alteration(claim: str) -> str | None:
    # تكرار الأعراض الجانبية: "up to 1 in 10 people" -> "more than half of people"
    freq = re.sub(r"\b(?:up to )?1 in [\d,]+(?: people)?", "more than half of people", claim,
                  count=1, flags=re.IGNORECASE)
    if freq != claim:
        return _fix_case(freq)
    # الأفضل رقم معه وحدة (جرعة، ساعات، حرارة)؛ وإلا أول رقم
    candidates = list(re.finditer(rf"\b(\d+(?:\.\d+)?)(?={_UNIT_AFTER})", claim, re.IGNORECASE)) \
        or list(re.finditer(r"\b(\d+(?:\.\d+)?)\b", claim))
    if candidates:
        m = candidates[0]
        raw = m.group(1)
        val = float(raw)
        new_val = 2 if val == 0 else val * 2
        new_raw = (f"{new_val:.{len(raw.split('.')[1])}f}" if "." in raw else str(int(new_val)))
        return _fix_case(claim[:m.start(1)] + new_raw + claim[m.end(1):])
    for word, num in _NUM_WORDS.items():
        m = re.search(rf"\b{word}\b", claim, re.IGNORECASE)
        if m:
            doubled = num * 2
            repl = _WORDS_BY_NUM.get(doubled, str(doubled))
            return _fix_case(claim[:m.start()] + repl + claim[m.end():])
    return None


def contraindication_inversion(claim: str) -> str | None:
    if not _CONDITIONS.search(claim):
        return None
    return _sub_first([
        (r"\b(?:you )?(?:do not|must not|should not) (take|use)\b", r"it is safe to \1"),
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
        (r"\bincreases?\b", "decreases"),
        (r"\b(?:decreases?|reduces?)\b", "increases"),
        (r"\bmay affect\b", "does not affect"),
        (r"\bcan affect\b", "does not affect"),
    ], claim)


FUNCS = {
    "negation_flip": negation_flip,
    "numerical_alteration": numerical_alteration,
    "contraindication_inversion": contraindication_inversion,
    "interaction_swap": interaction_swap,
}

# لكل فئة: الأنواع حسب الأولوية (أول وحدة بتنطبق بتنستعمل)
PREFERENCE = {
    "dosage_administration": ["numerical_alteration", "negation_flip"],
    "contraindications_pregnancy": ["contraindication_inversion", "negation_flip"],
    "interactions": ["interaction_swap", "negation_flip"],
    "adverse_effects_overdose": ["numerical_alteration", "negation_flip"],
    "storage_excipients": ["numerical_alteration", "negation_flip"],
}


def perturb(claim: str, category: str) -> tuple[str, str] | None:
    """بيرجع (نوع التعديل، النص الجديد) أو None."""
    for ptype in PREFERENCE.get(category, list(FUNCS)):
        new = FUNCS[ptype](claim)
        if new and new.strip().lower() != claim.strip().lower():
            return ptype, new
    return None
