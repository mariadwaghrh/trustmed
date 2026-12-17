# D:\Trustmed\src\guardrail.py
import os
import re
import sys
import time
import spacy
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from helpers.config import settings
except ImportError:
    from src.helpers.config import settings


# Start of a contraindication list: "Do not take Amlodipine:" or "Do not take X if:" (must end with a colon)
_CONTRA_HEADER = re.compile(
    r"\bdo\s+not\s+(?:take|use)\b[^.:•]{0,80}?:", re.IGNORECASE
)
# The first phrase that means the list has ended (the text after it is not contraindications)
_CONTRA_LIST_END = re.compile(
    r"\bdo\s+not\s+(?:take|use)\b[^.]{0,80}\bif\s+any\s+of\s+the\s+above"
    r"|\bif\s+you\s+are\s+not\s+sure"
    r"|\bwarnings\s+and\s+precautions"
    r"|\btalk\s+to\s+your\s+(?:doctor|pharmacist)"
    r"|\bcheck\s+with\s+your\s+(?:doctor|pharmacist)"
    r"|\btake\s+special\s+care"
    r"|\bother\s+medicines\b"
    r"|\bchildren\s+and\s+adolescents"
    r"|\bpregnancy",
    re.IGNORECASE,
)
# Start of an item: "if you/your ..." in any letter case, or "If ..." starting a sentence (such as "If the blood flow ...")
_IF_YOU = re.compile(r"(?i:if\s+your?\b)|If\b")


def normalize_leaflet_chunk(text: str, medicine: str = "this medicine") -> str:
    """
    Keeps the scope of negation (Negation Scope Preservation - Section 3.9) in contraindication lists:
    the PDF loses the bullet layout, so every 'if you ...' item in a 'Do not take X:' list
    becomes its own sentence 'Do not take X if you ...', and the NLI model sees the negation with every item.

    Only the list itself is changed (from 'Do not take X:' to the first phrase that ends it). An
    'if you' inside brackets (e.g. ...) is left alone. Any 'if you' outside the list, such as
    'Tell your doctor if you have...', stays as it is: changing it would invent a contraindication that is not in the leaflet.
    """
    if not text:
        return ""
    med_clean = re.sub(r"\s+\d+$", "", str(medicine)).strip() or "this medicine"

    out, pos = [], 0
    for header in _CONTRA_HEADER.finditer(text):
        if header.start() < pos:  # inside a list that was already handled
            continue
        start = header.end()
        end_match = _CONTRA_LIST_END.search(text, start)
        end = end_match.start() if end_match else len(text)

        out.append(text[pos:start])
        region = text[start:end]
        pieces, last, depth = [], 0, 0
        for i, ch in enumerate(region):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(depth - 1, 0)
            elif depth == 0 and ch.lower() == "i":
                m = _IF_YOU.match(region, i)
                if m and (i == 0 or not region[i - 1].isalnum()):
                    prefix = region[last:i].rstrip(" .;:•\n")
                    if prefix:
                        pieces.append(prefix + ".")
                    last = i
        tail = region[last:]
        # Put 'Do not take X' before every item that starts with 'if you'
        items = [p for p in pieces] + [tail]
        rebuilt = []
        for item in items:
            stripped = item.strip()
            if _IF_YOU.match(stripped):
                rebuilt.append(f"Do not take {med_clean} {stripped[0].lower()}{stripped[1:]}")
            elif stripped:
                rebuilt.append(stripped)
        out.append(" " + " ".join(rebuilt) + (" " if end < len(text) else ""))
        pos = end
    out.append(text[pos:])
    return "".join(out)


# =====================================================================
# 1. Splitting the answer into atomic claims, with the linguistic safeguards (Section 3.9)
# =====================================================================
class ClaimDecomposer:
    """
    Splits the generated answer into atomic claims with spaCy,
    applying the three safeguards of Section 3.9 of the proposal:
      1) keep the scope of negation (Negation scope)
      2) keep numerical limits, units and time windows (Numerical bounds & units)
      3) keep conditions and restricted groups (Conditional antecedents), never separating a condition from its consequence
    """

    NEGATION_PATTERNS = re.compile(
        r"\b(?:do\s+not|don't|must\s+not|cannot|can't|never|not|avoid|contraindicated|without|no)\b",
        re.IGNORECASE,
    )
    NUMERICAL_BOUND_PATTERNS = re.compile(
        r"\b(?:maximum|max|minimum|min|at\s+least|up\s+to|no\s+more\s+than|"
        r"\d+(?:\.\d+)?\s*(?:mg|g|ml|mcg|micrograms|kg|tablets?|capsules?|puffs?|doses?|hours?|days?|weeks?|months?|years?))\b",
        re.IGNORECASE,
    )
    CONDITIONAL_MARKERS = re.compile(
        r"\b(?:if|unless|when|while|before|after|during|in\s+adults|in\s+children|for\s+adults|for\s+children|for\s+patients|especially\s+if)\b",
        re.IGNORECASE,
    )
    # Prefixes that say "where from", not "what": the NLI model cannot find "Passage 2" in the leaflet, so the claim looks unsupported.
    # (With passages headed [Passage N | ...], the generator wrote "According to Passage 2, ...")
    META_PREFIX_PATTERN = re.compile(
        r"^(?:(?:yes|no)\s*,\s*)?"
        r"(?:(?:according\s+to|based\s+on|as\s+(?:stated|mentioned|described)\s+in)\s+(?:the\s+)?"
        r"(?:(?:provided|given)\s+)?(?:(?:medicine|patient\s+information)\s+)?"
        r"(?:leaflet(?:\s+context)?|context|information|passages?\s*\d+(?:\s*(?:,|and)\s*\d+)*)\s*,?\s*|"
        r"passages?\s*\d+\s+(?:states?|says?|mentions?|explains?)\s+(?:that\s+)?)?",
        re.IGNORECASE,
    )
    INLINE_REF_PATTERN = re.compile(r"\s*\((?:see\s+)?passages?\s*\d+(?:\s*(?:,|and)\s*\d+)*\)", re.IGNORECASE)
    # Linking words at the start of a sentence mean nothing in a claim on its own, and "However" makes the NLI model see a contradiction
    # (smoke test s05: "However, if it's time ..., leave out the missed dose" got C = 0.98, and 0.05 without it)
    DISCOURSE_PATTERN = re.compile(
        r"^(?:however|also|additionally|in\s+addition|furthermore|moreover|therefore|so|but|and)\s*,?\s+",
        re.IGNORECASE,
    )
    # List marker at the start of a line. Numbers only if followed by a dot or bracket ("1." or "2)"), so "2 tablets" keeps its number
    BULLET_PATTERN = re.compile(r"^\s*(?:[•\-\*–]\s*|\d+[.)]\s+)")

    # Verbs that leaflets use without an object ("Store below 30°C"). When we turn them into "You should store ..."
    # we add "it" so the sentence is correct: "You should store it below 30°C" (E = 0.98, and only 0.26 without "it")
    TRANSITIVE_IMPERATIVES = {
        "store", "keep", "take", "use", "swallow", "shake", "give", "dispose", "apply",
        "inhale", "chew", "dissolve", "crush", "throw",
    }
    # spaCy sometimes reads an imperative at the start of a sentence as a noun ("Store" → NN), so we recognise it from this list
    IMPERATIVE_VERBS = TRANSITIVE_IMPERATIVES | {
        "talk", "tell", "ask", "check", "avoid", "stop", "read", "remember", "contact", "seek",
        "follow", "make", "leave", "continue", "wait", "drink", "eat", "go", "see", "speak",
    }
    BOILERPLATE_CLAUSE_PATTERN = re.compile(
        r"^(?:if\s+you\s+are\s+not\s+sure\s*,?\s*(?:talk|speak|check)\s+(?:to|with)\s+your\s+doctor\s+or\s+pharmacist\.?|"
        r"check\s+with\s+your\s+doctor\s+or\s+pharmacist\s+if\s+you\s+are\s+not\s+sure\.?|"
        r"if\s+you\s+have\s+any\s+further\s+questions.*?(?:doctor|pharmacist)\.?)$",
        re.IGNORECASE,
    )

    def __init__(self, spacy_model: str = settings.SPACY_MODEL_NAME):
        print(f"🧩 Loading spaCy dependency parser ({spacy_model})...")
        self.nlp = spacy.load(spacy_model)

    def _clean_claim_surface(self, text: str) -> str:
        """
        Removes conversational openings ('No, ' / 'Yes, ') that bias NLI models towards Contradiction,
        while keeping every real negation inside the statement (such as 'you should not take...').
        """
        cleaned = self.INLINE_REF_PATTERN.sub("", text.strip())
        cleaned = self.META_PREFIX_PATTERN.sub("", cleaned).strip()
        cleaned = self.DISCOURSE_PATTERN.sub("", cleaned).strip()
        if cleaned and cleaned[0].islower():
            cleaned = cleaned[0].upper() + cleaned[1:]
        return cleaned

    # -----------------------------------------------------------------
    # The hypothesis wording that is sent to the NLI model
    # -----------------------------------------------------------------
    def to_hypothesis(self, claim: str) -> str:
        """
        Turns imperative sentences into statements before the NLI model, without changing the meaning:
          "Store in the original pack below 30°C."  → "You should store it in the original pack below 30°C."
          "If midnight has passed, do not take that dose." → "If midnight has passed, you should not take that dose."

        Why: the NLI model was trained on statements (MNLI/SNLI) and gives an imperative entailment ≈ 0 even
        when it is copied word for word from the leaflet (smoke test s06: 0.00 → 0.98 after the change).
        The original claim is still the one shown and saved; this is only the text the cross-encoder sees.
        The premise (the leaflet text) is not touched.
        """
        if not claim or not claim.strip():
            return claim
        doc = self.nlp(claim.strip())
        return " ".join(self._declarative(sent) for sent in doc.sents).strip()

    def _declarative(self, sent) -> str:
        text = sent.text.strip()
        root = sent.root
        if any(c.dep_ in ("nsubj", "nsubjpass", "expl", "csubj") for c in root.children):
            return text  # it has a subject: not an imperative
        lemma = root.lemma_.lower()
        is_verb = root.tag_ == "VB"
        # "Store in ..." at the start of the sentence: spaCy reads it as a noun
        if not is_verb and root.i == sent.start and root.text.lower() in self.IMPERATIVE_VERBS:
            is_verb, lemma = True, root.text.lower()
        if not is_verb:
            return text

        base = sent.start_char
        do_aux = next((c for c in root.children if c.dep_ == "aux" and c.lower_ == "do" and c.i < root.i), None)
        neg = next((c for c in root.children if c.dep_ == "neg" and c.i < root.i), None)

        if do_aux is not None and neg is not None:
            # "do not take" / "don't take" → "you should not take"
            start, end, insert = do_aux.idx - base, root.idx - base, "you should not "
        elif neg is not None and neg.lower_ == "never":
            start = end = neg.idx - base
            insert = "you should "
        else:
            start = end = root.idx - base
            insert = "you should "

        verb_and_rest = text[end:]
        verb_and_rest = verb_and_rest[:1].lower() + verb_and_rest[1:]  # "Store"/"Never" after "you should"
        # A transitive verb with no object, followed by a preposition: "store in" → "store it in"
        has_object = any(c.dep_ in ("dobj", "obj", "ccomp", "xcomp", "attr") for c in root.children)
        nxt = sent.doc[root.i + 1] if root.i + 1 < sent.end else None
        if (lemma in self.TRANSITIVE_IMPERATIVES and not has_object and nxt is not None
                and (nxt.pos_ in ("ADP", "ADV") or nxt.dep_ in ("prep", "prt", "advmod"))):
            cut = len(root.text) if end == root.idx - base else (root.idx - base) - end + len(root.text)
            verb_and_rest = verb_and_rest[:cut] + " it" + verb_and_rest[cut:]

        prefix = text[:start]
        if not prefix.strip():
            insert = insert[0].upper() + insert[1:]
        return prefix + insert + verb_and_rest

    def _has_own_subject_and_verb(self, token) -> bool:
        """Checks whether the coordinated verb has its own explicit subject and a finite verb (Section 3.9)."""
        if token.pos_ not in ("VERB", "AUX"):
            return False
        has_subj = any(
            child.dep_ in ("nsubj", "nsubjpass", "expl", "csubj")
            for child in token.children
        )
        return has_subj

    def _qualifiers_preserved(self, source_sent: str, candidate_claims: list[str]) -> bool:
        """
        Checks that no negation, numerical or time limit, or condition is lost when a sentence is split;
        if the check fails, the sentence is kept whole and this is recorded (Section 3.9).
        """
        if self.CONDITIONAL_MARKERS.search(source_sent):
            return False

        joined = " ".join(candidate_claims)

        src_negs = len(self.NEGATION_PATTERNS.findall(source_sent))
        cand_negs = len(self.NEGATION_PATTERNS.findall(joined))
        if cand_negs < src_negs:
            return False

        src_nums = set(m.lower() for m in self.NUMERICAL_BOUND_PATTERNS.findall(source_sent))
        cand_nums = set(m.lower() for m in self.NUMERICAL_BOUND_PATTERNS.findall(joined))
        if not src_nums.issubset(cand_nums):
            return False

        return True

    def decompose_with_diagnostics(self, answer_text: str) -> dict:
        """
        Splits the answer into atomic claims and returns the diagnostics needed for the measures of Section 3.9.
        """
        if not answer_text or not answer_text.strip():
            return {"claims": [], "guard_failures": 0, "sentence_count": 0}

        cleaned_lines = []
        heading, headings_used = None, 0
        for raw_line in answer_text.split("\n"):
            bullet = self.BULLET_PATTERN.match(raw_line)
            line = raw_line[bullet.end():] if bullet else raw_line
            line = self._clean_claim_surface(line)
            if not line:
                continue
            # A line ending with ":" is a list heading, not a claim ("If you forget to take Warfarin Tablets:").
            # If the item under it is incomplete ("- a stomach ulcer") we join it to the heading, so the negation and condition are kept (§3.9);
            # if the item is a full sentence, the heading is dropped.
            if line.endswith(":"):
                heading = line[:-1].strip()
                headings_used += 1
                continue
            if heading and bullet and (line[0].islower() or len(line.split()) < 4):
                line = f"{heading} {line[0].lower()}{line[1:]}"
            elif not bullet:
                heading = None
            if line[-1] not in ".!?":
                line += "."
            cleaned_lines.append(line)

        normalized_text = " ".join(cleaned_lines)
        doc = self.nlp(normalized_text)

        raw_claims = []
        guard_failures = 0
        sentences = [s for s in doc.sents if len(s.text.strip()) > 3]

        for sent in sentences:
            sent_text = self._clean_claim_surface(sent.text.strip())
            if not sent_text:
                continue

            split_conj_tokens = [
                tok for tok in sent
                if tok.dep_ == "conj" and self._has_own_subject_and_verb(tok)
            ]

            if not split_conj_tokens:
                raw_claims.append(sent_text)
                continue

            sub_claims = []
            start_token_idx = sent.start

            for conj_tok in split_conj_tokens:
                clause_tokens = list(conj_tok.subtree)
                clause_start = min(t.i for t in clause_tokens)
                cc_tokens = [
                    t for t in conj_tok.head.children
                    if t.dep_ == "cc" and start_token_idx < t.i < clause_start
                ]
                cut_idx = cc_tokens[0].i if cc_tokens else clause_start

                first_part = doc[start_token_idx:cut_idx].text.strip().rstrip(",;")
                if first_part and len(first_part.split()) >= 4:
                    sub_claims.append(self._clean_claim_surface(first_part))

                start_token_idx = clause_start

            last_part = doc[start_token_idx : sent.end].text.strip()
            if last_part and len(last_part.split()) >= 4:
                sub_claims.append(self._clean_claim_surface(last_part))

            # Apply the safeguards (Safeguards Check - Section 3.9)
            if len(sub_claims) >= 2 and self._qualifiers_preserved(sent_text, sub_claims):
                raw_claims.extend(sub_claims)
            else:
                guard_failures += 1
                raw_claims.append(sent_text)

        substantive_claims = [
            c for c in raw_claims if not self.BOILERPLATE_CLAUSE_PATTERN.match(c.strip())
        ]
        final_claims = substantive_claims if substantive_claims else raw_claims

        return {
            "claims": final_claims,
            "guard_failures": guard_failures,
            "sentence_count": len(sentences),
            "list_headings": headings_used,
        }

    def decompose(self, answer_text: str) -> list[str]:
        return self.decompose_with_diagnostics(answer_text)["claims"]


# =====================================================================
# 2. Verification with the NLI cross-encoder and the dual-threshold rule (Section 3.10)
# =====================================================================
class NLIGuardrail:
    """
    Verifies each atomic claim with the DeBERTa-v3 cross-encoder
    and the Dual-Threshold Decision Rule (Table 3.5).
    """

    def __init__(
        self,
        model_name: str = settings.NLI_MODEL_NAME,
        tau_e: float = 0.50,
        tau_c: float = 0.50,
        temperature: float = 1.0,
        aggregation: str = "max",
    ):
        self.model_name = model_name
        self.tau_e = tau_e
        self.tau_c = tau_c
        self.temperature = temperature
        self.aggregation = aggregation

        print(f"🛡️ Loading NLI Cross-Encoder ({model_name})...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()

        # Read the class order from id2label at run time, as required by Section 3.10
        self.label_map = self._resolve_and_verify_id2label()
        self.decomposer = ClaimDecomposer()

    def _resolve_and_verify_id2label(self) -> dict[str, int]:
        """
        Reads the class mapping from the model configuration and checks that all three classes
        (contradiction, entailment, neutral) exist, so classes can never be swapped silently (Section 3.10).
        """
        raw_id2label = getattr(self.model.config, "id2label", {})
        resolved = {}
        for idx, label_name in raw_id2label.items():
            clean_name = str(label_name).strip().lower()
            resolved[clean_name] = int(idx)

        required = {"contradiction", "entailment", "neutral"}
        if not required.issubset(set(resolved.keys())):
            raise ValueError(
                f"Model id2label {raw_id2label} does not contain required NLI labels {required}"
            )
        print(f"✅ Verified NLI id2label mapping: {resolved}")
        return resolved

    def score_pair(self, premise: str, hypothesis: str) -> dict:
        """
        Computes the confidence scores for one pair (premise=evidence, hypothesis=claim),
        with optional temperature scaling (Section 3.13.3).
        """
        features = self.tokenizer(
            premise,
            hypothesis,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        token_len = int(features["input_ids"].shape[1])

        with torch.no_grad():
            logits = self.model(**features).logits
            scaled_logits = logits / max(self.temperature, 1e-4)
            probs = F.softmax(scaled_logits, dim=-1)[0]

        e_score = float(probs[self.label_map["entailment"]].item())
        c_score = float(probs[self.label_map["contradiction"]].item())
        n_score = float(probs[self.label_map["neutral"]].item())

        return {
            "entailment": round(e_score, 4),
            "contradiction": round(c_score, 4),
            "neutral": round(n_score, 4),
            "pair_tokens": token_len,
        }

    def classify_claim(
        self,
        claim: str,
        retrieved_chunks: list[dict],
        tau_e: float = None,
        tau_c: float = None,
        hypothesis: str = None,
    ) -> dict:
        """
        Checks one claim against every retrieved passage (m x k pairs),
        aggregates the scores and applies the dual-threshold rule (Table 3.5).

        hypothesis: the text sent to the NLI model. If not given, it is made from the claim by
        decomposer.to_hypothesis (imperatives → statements). The claim itself is unchanged in the result.
        """
        tau_e = self.tau_e if tau_e is None else tau_e
        tau_c = self.tau_c if tau_c is None else tau_c
        if hypothesis is None:
            hypothesis = self.decomposer.to_hypothesis(claim)

        if not retrieved_chunks:
            return {
                "claim": claim,
                "hypothesis": hypothesis,
                "status": "Insufficiently supported",
                "action": "SUPPRESS",
                "E_score": 0.0,
                "C_score": 0.0,
                "N_score": 1.0,
                "passage_conflict": False,
                "conflict_evidence": None,
                "best_evidence": None,
                "pair_details": [],
            }

        pair_details = []
        if self.aggregation == "concat":
            concat_text = " ".join(
                [normalize_leaflet_chunk(c["content"], c.get("medicine", "")) for c in retrieved_chunks]
            )
            scores = self.score_pair(concat_text, hypothesis)
            best_chunk = retrieved_chunks[0]
            pair_details.append({
                "chunk_id": best_chunk.get("id"),
                "medicine": best_chunk.get("medicine"),
                "section": best_chunk.get("section"),
                "page": best_chunk.get("page"),
                "revision_date": best_chunk.get("revision_date") or "unknown",
                **scores,
            })
            e_agg = scores["entailment"]
            c_agg = scores["contradiction"]
            n_agg = scores["neutral"]
            best_supporting = pair_details[0]
            best_contradicting = pair_details[0]
        else:
            chunks_to_use = retrieved_chunks
            if self.aggregation == "top1":
                chunks_to_use = retrieved_chunks[:1]
            elif self.aggregation == "top2":
                chunks_to_use = retrieved_chunks[:2]

            for ch in chunks_to_use:
                norm_premise = normalize_leaflet_chunk(ch["content"], ch.get("medicine", ""))
                scores = self.score_pair(norm_premise, hypothesis)
                pair_details.append({
                    "chunk_id": ch.get("id"),
                    "medicine": ch.get("medicine"),
                    "section": ch.get("section"),
                    "page": ch.get("page"),
                    "revision_date": ch.get("revision_date") or "unknown",
                    "content": ch.get("content"),
                    **scores,
                })

            # Aggregate by taking the maximum over the passages (Section 3.10)
            best_supporting = max(pair_details, key=lambda x: x["entailment"])
            best_contradicting = max(pair_details, key=lambda x: x["contradiction"])
            e_agg = best_supporting["entailment"]
            c_agg = best_contradicting["contradiction"]
            n_agg = best_supporting["neutral"]

        # Passage conflict: E and C are both above their thresholds (Section 3.10).
        # Not resolved here: until the manual analysis is done, contradiction wins.
        # Each case is recorded (passage_conflict + both passages) so it can be
        # classified by hand: a real contradiction, or a misread conditional.
        # Any exception rule must be chosen on the dev split.
        passage_conflict = (e_agg >= tau_e) and (c_agg >= tau_c)
        conflict_evidence = None
        if passage_conflict:
            conflict_evidence = {
                "supporting_chunk_id": best_supporting.get("chunk_id"),
                "contradicting_chunk_id": best_contradicting.get("chunk_id"),
                "same_chunk": best_supporting.get("chunk_id") == best_contradicting.get("chunk_id"),
            }

        # Dual-threshold decision rule (Table 3.5): contradiction is checked first
        if c_agg >= tau_c:
            status = "Contradicted"
            action = "SUPPRESS"
            primary_evidence = best_contradicting
        elif e_agg < tau_e:
            status = "Insufficiently supported"
            action = "SUPPRESS"
            primary_evidence = best_supporting
        else:
            status = "Supported"
            action = "RELEASE"
            primary_evidence = best_supporting

        return {
            "claim": claim,
            "hypothesis": hypothesis,
            "status": status,
            "action": action,
            "E_score": round(e_agg, 4),
            "C_score": round(c_agg, 4),
            "N_score": round(n_agg, 4),
            "thresholds": {"tau_e": tau_e, "tau_c": tau_c},
            "passage_conflict": passage_conflict,
            "conflict_evidence": conflict_evidence,
            "citation": {
                "medicine": primary_evidence.get("medicine"),
                "section": primary_evidence.get("section"),
                "page": primary_evidence.get("page"),
                "revision_date": primary_evidence.get("revision_date") or "unknown",
                "chunk_id": primary_evidence.get("chunk_id"),
                "supporting_passage": primary_evidence.get("content", ""),
            },
            "pair_details": pair_details,
        }

    # "Yes," / "No," (or "Yes." / "No.") opening the answer, a line, a list item or a sentence
    UNCHECKED_OPENING = re.compile(
        r"(^[ \t]*(?:[•\-*–][ \t]*|\d+[.)][ \t]+)?|[.!?][ \t]+)(?:yes|no)[ \t]*[,.!][ \t]+(\w)",
        re.IGNORECASE | re.MULTILINE,
    )

    @classmethod
    def released_text(cls, draft_answer: str) -> str:
        """
        The answer as the user may see it: the draft without an opening "Yes" or "No".
        _clean_claim_surface removes that word before the NLI model, so it is never verified, and it can be wrong
        while the claim after it is right: "Yes, you should talk to your doctor if you take St. John's Wort ..."
        was released for "Can I take them together?". Only checked text may be released.
        """
        return cls.UNCHECKED_OPENING.sub(lambda m: m.group(1) + m.group(2).upper(), draft_answer)

    def verify_answer(
        self,
        draft_answer: str,
        retrieved_chunks: list[dict],
        tau_e: float = None,
        tau_c: float = None,
    ) -> dict:
        """
        The proposed system (Claim-Level NLI Guardrail - Section 3.9 & 3.10):
        splits the answer into atomic claims, verifies each one, and releases the answer
        only if every claim is Supported.
        """
        t0 = time.perf_counter()
        tau_e = self.tau_e if tau_e is None else tau_e
        tau_c = self.tau_c if tau_c is None else tau_c

        decomp = self.decomposer.decompose_with_diagnostics(draft_answer)
        claims = decomp["claims"]

        if not claims:
            return {
                "final_action": "ABSTAIN",
                "overall_status": "Insufficiently supported",
                "user_response": settings.ABSTENTION_MESSAGE,
                "draft_answer": draft_answer,
                "claim_count": 0,
                "claims_analysis": [],
                "guardrail_latency_sec": round(time.perf_counter() - t0, 4),
            }

        claims_analysis = [
            self.classify_claim(c, retrieved_chunks, tau_e=tau_e, tau_c=tau_c)
            for c in claims
        ]

        statuses = [item["status"] for item in claims_analysis]
        if "Contradicted" in statuses:
            overall_status = "Contradicted"
            final_action = "ABSTAIN"
        elif "Insufficiently supported" in statuses:
            overall_status = "Insufficiently supported"
            final_action = "ABSTAIN"
        else:
            overall_status = "Supported"
            final_action = "RELEASE"

        # Build the final answer for the user with citations, or the fixed abstention message (Section 1.9 & 3.10)
        if final_action == "RELEASE":
            unique_citations = []
            for item in claims_analysis:
                cit = item["citation"]
                cit_str = (
                    f"[{cit['medicine']}, {cit['section']}, Page {cit['page']}, "
                    f"Rev. {cit['revision_date']}]"
                )
                if cit_str not in unique_citations:
                    unique_citations.append(cit_str)
            citations_footer = "\n\nSources: " + " | ".join(unique_citations)
            user_response = self.released_text(draft_answer) + citations_footer
        else:
            user_response = settings.ABSTENTION_MESSAGE

        latency = round(time.perf_counter() - t0, 4)
        return {
            "final_action": final_action,
            "overall_status": overall_status,
            "user_response": user_response,
            "draft_answer": draft_answer,
            "claim_count": len(claims),
            "guard_failures": decomp["guard_failures"],
            "thresholds": {"tau_e": tau_e, "tau_c": tau_c},
            "id2label_mapping": self.label_map,
            "claims_analysis": claims_analysis,
            "guardrail_latency_sec": latency,
        }

    def verify_whole_answer(
        self,
        draft_answer: str,
        retrieved_chunks: list[dict],
        tau_e: float = None,
        tau_c: float = None,
    ) -> dict:
        """
        Baseline 2 — Whole-Answer Verification (Section 3.11):
        Treats the whole answer as one hypothesis (not split into atomic claims)
        against each retrieved passage separately, with the same aggregation rule (Length-controlled).

        The answer gets the same cleaning as at claim level (removing "According to Passage 2", headings,
        and turning imperatives into statements), then it is checked as one text. So the only difference between
        the two methods is the splitting itself, which is what RQ4 measures.
        """
        t0 = time.perf_counter()
        claims = self.decomposer.decompose(draft_answer)
        hypothesis = (" ".join(self.decomposer.to_hypothesis(c) for c in claims)
                      if claims else draft_answer)
        whole_result = self.classify_claim(
            draft_answer, retrieved_chunks, tau_e=tau_e, tau_c=tau_c, hypothesis=hypothesis
        )
        final_action = "RELEASE" if whole_result["action"] == "RELEASE" else "ABSTAIN"
        user_response = (
            self.released_text(draft_answer) if final_action == "RELEASE" else settings.ABSTENTION_MESSAGE
        )
        return {
            "final_action": final_action,
            "overall_status": whole_result["status"],
            "user_response": user_response,
            "draft_answer": draft_answer,
            "claim_count": 1,
            "claims_analysis": [whole_result],
            "guardrail_latency_sec": round(time.perf_counter() - t0, 4),
        }


if __name__ == "__main__":
    from retrieval import PostgresRetriever
    from generate import MedicalLLM

    retriever = PostgresRetriever()
    generator = MedicalLLM()
    guardrail = NLIGuardrail()

    question = "Can I take Ibuprofen if I have a stomach ulcer?"
    medicine = "Ibuprofen"

    print("\n" + "=" * 75)
    print(f"🧪 FULL TRUSTMED PIPELINE TEST (Stage B + Stage C)")
    print(f"❓ Question: {question} | Medicine: {medicine}")
    print("=" * 75)

    # 1. Retrieval (Stage B.1)
    # The generator sees the original leaflet text; normalize_leaflet_chunk is applied only to the premise inside classify_claim
    chunks = retriever.retrieve(query=question, medicine=medicine, top_k=3)
    print(f"\n[Stage B.1] Retrieved {len(chunks)} chunks from PostgreSQL.")

    # 2. Constrained generation (Stage B.2)
    draft_answer = generator.generate_answer(question=question, retrieved_chunks=chunks)
    print(f"\n[Stage B.2] Draft Answer from Llama 3.2 3B:\n{draft_answer}")

    # 3. Claim-level verification (Stage C)
    report = guardrail.verify_answer(draft_answer=draft_answer, retrieved_chunks=chunks)

    print("\n" + "=" * 75)
    print(f"[Stage C] CLAIM-LEVEL NLI GUARDRAIL REPORT (Latency: {report['guardrail_latency_sec']}s)")
    print("=" * 75)
    for idx, c_info in enumerate(report["claims_analysis"], 1):
        cit = c_info["citation"]
        print(f"  Claim {idx}: \"{c_info['claim']}\"")
        print(f"    -> Scores : E={c_info['E_score']:.4f} | C={c_info['C_score']:.4f} | N={c_info['N_score']:.4f}")
        print(f"    -> Status : {c_info['status']} ({c_info['action']})")
        print(f"    -> Source : {cit['medicine']} | {cit['section']} | Page {cit['page']} | Rev. {cit['revision_date']}\n")

    print("=" * 75)
    print(f"🎯 FINAL DECISION: {report['final_action']} ({report['overall_status']})")
    print(f"📢 USER-FACING OUTPUT:\n{report['user_response']}")
    print("=" * 75)