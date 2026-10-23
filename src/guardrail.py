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


# =====================================================================
# 1. تفكيك الإجابة إلى ادعاءات ذرية مع الحواجز اللغوية (Section 3.9)
# =====================================================================
class ClaimDecomposer:
    """
    يقوم بتقسيم الإجابة المولدة إلى ادعاءات ذرية (Atomic Claims) باستخدام spaCy
    مع تطبيق الحواجز الثلاثة المحددة في القسم 3.9 من المقترح:
      1) الحفاظ على نطاق النفي (Negation scope)
      2) الحفاظ على الحدود الرقمية والوحدات والنوافذ الزمنية (Numerical bounds & units)
      3) الحفاظ على جمل الشرط والفئات المقيدة (Conditional antecedents) وتكرارها عند اللزوم
    """

    NEGATION_PATTERNS = re.compile(
        r"\b(?:do\s+not|don't|must\s+not|cannot|can't|never|not|avoid|contraindicated|without)\b",
        re.IGNORECASE,
    )
    NUMERICAL_BOUND_PATTERNS = re.compile(
        r"\b(?:maximum|max|minimum|min|at\s+least|up\s+to|no\s+more\s+than|"
        r"\d+(?:\.\d+)?\s*(?:mg|g|ml|mcg|micrograms|kg|tablets?|capsules?|puffs?|doses?|hours?|days?|weeks?|months?|years?))\b",
        re.IGNORECASE,
    )
    CONDITIONAL_MARKERS = re.compile(
        r"^(?:if|unless|when|while|before|after|during|in\s+adults|in\s+children|for\s+adults|for\s+children|for\s+patients)\b",
        re.IGNORECASE,
    )

    def __init__(self, spacy_model: str = settings.SPACY_MODEL_NAME):
        print(f"🧩 Loading spaCy dependency parser ({spacy_model})...")
        self.nlp = spacy.load(spacy_model)

    def _has_own_subject_and_verb(self, token) -> bool:
        """يتحقق مما إذا كان الفعل المعطوف يمتلك فاعلاً مستقلاً وفعلًا مصرفاً (Section 3.9)."""
        if token.pos_ not in ("VERB", "AUX"):
            return False
        has_subj = any(
            child.dep_ in ("nsubj", "nsubjpass", "expl", "csubj")
            for child in token.children
        )
        return has_subj

    def _extract_leading_condition(self, sent_doc) -> str:
        """يستخرج الشرط المتقدم (مثل 'If you are pregnant, ...') لتكراره مع الجمل المعطوفة."""
        for token in sent_doc:
            if token.dep_ == "advcl" and token.i < sent_doc[0].i + len(sent_doc) // 2:
                subtree_tokens = list(token.subtree)
                if subtree_tokens and self.CONDITIONAL_MARKERS.search(subtree_tokens[0].text):
                    cond_text = sent_doc[subtree_tokens[0].i : subtree_tokens[-1].i + 1].text.strip()
                    return cond_text.rstrip(",")
        return ""

    def _qualifiers_preserved(self, source_sent: str, candidate_claims: list[str]) -> bool:
        """
        يتحقق من عدم ضياع أي أداة نفي أو حد رقمي/زمني أثناء التقسيم الفرعي؛
        إذا فشل الفحص، تُترك الجملة كاملة بدون تقسيم ويُسجل ذلك (Section 3.9).
        """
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
        يقسم الإجابة إلى ادعاءات ذرية ويعيد سجل التشخيص لحساب المقاييس المذكورة في القسم 3.9.
        """
        if not answer_text or not answer_text.strip():
            return {"claims": [], "guard_failures": 0, "sentence_count": 0}

        # تنظيف النقاط (Bullet points) والأسطر
        cleaned_lines = []
        for raw_line in answer_text.split("\n"):
            line = re.sub(r"^[\s•\-\*\d\.\)]+", "", raw_line).strip()
            if line:
                if line[-1] not in ".!?":
                    line += "."
                cleaned_lines.append(line)

        normalized_text = " ".join(cleaned_lines)
        doc = self.nlp(normalized_text)

        final_claims = []
        guard_failures = 0
        sentences = [s for s in doc.sents if len(s.text.strip()) > 3]

        for sent in sentences:
            sent_text = sent.text.strip()
            # البحث عن نقاط العطف بين جملتين مستقلتين لكل منهما فاعل وفعل
            split_conj_tokens = [
                tok for tok in sent
                if tok.dep_ == "conj" and self._has_own_subject_and_verb(tok)
            ]

            if not split_conj_tokens:
                final_claims.append(sent_text)
                continue

            # محاولة التقسيم عند أداة العطف مع الحفاظ على الشرط المتقدم
            leading_cond = self._extract_leading_condition(sent)
            sub_claims = []
            start_token_idx = sent.start

            for conj_tok in split_conj_tokens:
                # إيجاد بداية الجملة المعطوفة (أو أداة العطف cc قبلها)
                clause_tokens = list(conj_tok.subtree)
                clause_start = min(t.i for t in clause_tokens)
                cc_tokens = [
                    t for t in conj_tok.head.children
                    if t.dep_ == "cc" and start_token_idx < t.i < clause_start
                ]
                cut_idx = cc_tokens[0].i if cc_tokens else clause_start

                first_part = doc[start_token_idx:cut_idx].text.strip().rstrip(",;")
                if first_part and len(first_part.split()) >= 3:
                    sub_claims.append(first_part)

                # بداية الجزء التالي بعد أداة العطف
                next_start = clause_start
                start_token_idx = next_start

            last_part = doc[start_token_idx : sent.end].text.strip()
            if last_part and len(last_part.split()) >= 3:
                if leading_cond and not self.CONDITIONAL_MARKERS.search(last_part):
                    last_part = f"{leading_cond}, {last_part[0].lower() + last_part[1:]}"
                sub_claims.append(last_part)

            # تطبيق حواجز الحماية (Safeguards Check - Section 3.9)
            if len(sub_claims) >= 2 and self._qualifiers_preserved(sent_text, sub_claims):
                final_claims.extend(sub_claims)
            else:
                guard_failures += 1
                final_claims.append(sent_text)

        return {
            "claims": final_claims,
            "guard_failures": guard_failures,
            "sentence_count": len(sentences),
        }

    def decompose(self, answer_text: str) -> list[str]:
        return self.decompose_with_diagnostics(answer_text)["claims"]


# =====================================================================
# 2. التحقق عبر NLI Cross-Encoder وقاعدة العتبتين (Section 3.10)
# =====================================================================
class NLIGuardrail:
    """
    يطبق التحقق على مستوى الادعاء الذري باستخدام DeBERTa-v3 Cross-Encoder
    وقاعدة العتبتين (Dual-Threshold Decision Rule - Table 3.5).
    """

    def __init__(
        self,
        model_name: str = settings.NLI_MODEL_NAME,
        tau_e: float = settings.TAU_E,
        tau_c: float = settings.TAU_C,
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

        # التحقق الديناميكي من ترتيب الفئات عبر id2label كما هو محدد في القسم 3.10
        self.label_map = self._resolve_and_verify_id2label()
        self.decomposer = ClaimDecomposer()

    def _resolve_and_verify_id2label(self) -> dict[str, int]:
        """
        يستخرج خريطة الفئات ديناميكياً من إعدادات الموديل ويتأكد من وجود الفئات الثلاث
        (contradiction, entailment, neutral) لمنع أي انعكاس صامت في الفئات (Section 3.10).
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
        يحسب درجات الثقة (Confidence Scores) لزوج (premise=evidence, hypothesis=claim)
        مع دعم معايرة درجة الحرارة (Temperature Scaling - Section 3.13.3).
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
    ) -> dict:
        """
        يفحص ادعاءً واحداً مقابل جميع المقاطع المسترجعة (m x k pairs)
        ويجمع الدرجات ويطبق قاعدة العتبتين (Table 3.5).
        """
        tau_e = self.tau_e if tau_e is None else tau_e
        tau_c = self.tau_c if tau_c is None else tau_c

        if not retrieved_chunks:
            return {
                "claim": claim,
                "status": "Insufficiently supported",
                "action": "SUPPRESS",
                "E_score": 0.0,
                "C_score": 0.0,
                "N_score": 1.0,
                "passage_conflict": False,
                "best_evidence": None,
                "pair_details": [],
            }

        pair_details = []
        if self.aggregation == "concat":
            concat_text = " ".join([c["content"] for c in retrieved_chunks])
            scores = self.score_pair(concat_text, claim)
            best_chunk = retrieved_chunks[0]
            pair_details.append({
                "chunk_id": best_chunk.get("id"),
                "medicine": best_chunk.get("medicine"),
                "section": best_chunk.get("section"),
                "page": best_chunk.get("page"),
                "revision_date": best_chunk.get("revision_date", "2025"),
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
                scores = self.score_pair(ch["content"], claim)
                pair_details.append({
                    "chunk_id": ch.get("id"),
                    "medicine": ch.get("medicine"),
                    "section": ch.get("section"),
                    "page": ch.get("page"),
                    "revision_date": ch.get("revision_date", "2025"),
                    "content": ch.get("content"),
                    **scores,
                })

            # التجميع بأخذ القيمة العظمى عبر المقاطع (Section 3.10)
            best_supporting = max(pair_details, key=lambda x: x["entailment"])
            best_contradicting = max(pair_details, key=lambda x: x["contradiction"])
            e_agg = best_supporting["entailment"]
            c_agg = best_contradicting["contradiction"]
            n_agg = min(p["neutral"] for p in pair_details)

        # رصد التضارب الشرطي بين المقاطع عندما يتجاوز كل من E و C عتبتيهما (Section 3.10)
        passage_conflict = (e_agg >= tau_e) and (c_agg >= tau_c)

        # قاعدة القرار ذات العتبتين (Table 3.5) — الأولوية للتناقض (Contradiction precedence)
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
            "status": status,
            "action": action,
            "E_score": round(e_agg, 4),
            "C_score": round(c_agg, 4),
            "N_score": round(n_agg, 4),
            "thresholds": {"tau_e": tau_e, "tau_c": tau_c},
            "passage_conflict": passage_conflict,
            "citation": {
                "medicine": primary_evidence.get("medicine"),
                "section": primary_evidence.get("section"),
                "page": primary_evidence.get("page"),
                "revision_date": primary_evidence.get("revision_date", "2025"),
                "chunk_id": primary_evidence.get("chunk_id"),
                "supporting_passage": primary_evidence.get("content", ""),
            },
            "pair_details": pair_details,
        }

    def verify_answer(
        self,
        draft_answer: str,
        retrieved_chunks: list[dict],
        tau_e: float = None,
        tau_c: float = None,
    ) -> dict:
        """
        النظام المقترح (Claim-Level NLI Guardrail - Section 3.9 & 3.10):
        يفكك الإجابة إلى ادعاءات ذرية، يتحقق من كل ادعاء، ولا يفرج عن الإجابة
        إلا إذا كانت جميع الادعاءات Supported.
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

        # صياغة الإجابة النهائية للمستخدم مع التوثيق أو رسالة الامتناع الثابتة (Section 1.9 & 3.10)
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
            user_response = draft_answer + citations_footer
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
        يتعامل مع الإجابة الكاملة كفرضية واحدة (بدون تفكيك إلى ادعاءات ذرية)
        مقابل كل مقطع مسترجع بشكل منفصل وبنفس قاعدة التجميع لضبط الطول (Length-controlled).
        """
        t0 = time.perf_counter()
        whole_result = self.classify_claim(
            draft_answer, retrieved_chunks, tau_e=tau_e, tau_c=tau_c
        )
        final_action = "RELEASE" if whole_result["action"] == "RELEASE" else "ABSTAIN"
        user_response = (
            draft_answer if final_action == "RELEASE" else settings.ABSTENTION_MESSAGE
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

    # 1. الاسترجاع (Stage B.1)
    chunks = retriever.retrieve(query=question, medicine=medicine, top_k=3)
    print(f"\n[Stage B.1] Retrieved {len(chunks)} chunks from PostgreSQL.")

    # 2. التوليد المقيد (Stage B.2)
    draft_answer = generator.generate_answer(question=question, retrieved_chunks=chunks)
    print(f"\n[Stage B.2] Draft Answer from Llama 3.2 3B:\n{draft_answer}")

    # 3. التحقق على مستوى الادعاء الذري (Stage C)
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
