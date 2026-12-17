# D:\Trustmed\src\generate.py
# =====================================================================
# TrustMed — Stage B: constrained answer generation (Section 3.8 of the proposal)
#
# What this file does: gives the local LLM (Llama 3.2 3B through Ollama) the question and
# the retrieved leaflet passages, and gets back a draft answer. The draft is NOT shown to the
# user directly: guardrail.py checks every claim in it first (Stage C).
#
# Fixed settings (Section 3.8):
#   - the system prompt is the proposal's prompt, word for word
#   - temperature 0 and seed 42, so the same question gives the same answer
#   - answers are capped at MAX_ANSWER_TOKENS (Section 3.11: the whole-answer baseline must fit
#     the cross-encoder's 512-token input together with one chunk)
#
# Usage:
#   python src/generate.py
#   python src/generate.py --question "Can I take ibuprofen when pregnant?" --medicine Ibuprofen
#   python src/generate.py --question "هل يمكن اخذ دواء ايبوبروفين؟" --medicine Ibuprofen --k 5
# =====================================================================
import os
import re
import sys
import time
import argparse
import httpx
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from helpers.config import settings
except ImportError:
    from src.helpers.config import settings

from retrieval import PostgresRetriever

# The constrained prompt from the proposal, word for word (Section 3.8)
SYSTEM_PROMPT = (
    "You are a medication information assistant. Answer the question "
    "using ONLY the provided leaflet context. If the context does not "
    "contain enough information to answer, say that the evidence is "
    "insufficient. Do not add information from outside the context."
)

# Longest answer the model may write, in tokens. A chunk is at most 256 tokens,
# so a chunk plus a 256-token answer stays inside the cross-encoder's 512-token
# limit (Section 3.11, whole-answer baseline).
MAX_ANSWER_TOKENS = 256

NS = 1e9   # Ollama reports durations in nanoseconds

# The end of a finished sentence: . ! or ? (with a closing quote or bracket), then a space or the end of the text.
# The dot of a list number ("2.") or of "e.g." does not end a sentence.
_SENTENCE_END = re.compile(r"(?<!\be\.g)(?<!\bi\.e)(?<!\betc)[.!?][\"'\u201d\u2019)\]]*(?=\s|$)")
_LIST_NUMBER = re.compile(r"(?:^|\n)[ \t]*\d+$")


def drop_unfinished_sentence(answer: str) -> tuple[str, str]:
    """
    For an answer that stopped at MAX_ANSWER_TOKENS: (the answer up to its last finished sentence or list item,
    the part that was dropped). The unfinished part would otherwise be checked as a claim, although the model never
    finished writing it. Nothing is added or reworded. If no sentence was finished, the answer becomes empty and
    the guardrail abstains.
    """
    answer = answer.strip()

    def last_stop(text):
        """Where the last finished sentence or line of the text ends."""
        ends = [m.end() for m in _SENTENCE_END.finditer(text) if not _LIST_NUMBER.search(text[:m.start()])]
        return max(ends[-1] if ends else 0, text.rfind("\n"))   # a finished list item may have no full stop

    kept = answer[:last_stop(answer)].rstrip()
    while kept.endswith(":"):                    # a list heading whose items were all dropped
        kept = kept[:last_stop(kept)].rstrip()
    return kept, answer[len(kept):].strip()


class MedicalLLM:
    def __init__(
        self,
        model_name: str = settings.LLM_MODEL_NAME,
        temperature: float = 0.0,
        seed: int = 42,
        max_answer_tokens: int = MAX_ANSWER_TOKENS,
        base_url: str = None,
    ):
        self.base_url = (base_url or settings.OLLAMA_URL).rstrip("/")
        self.is_local = any(h in self.base_url for h in ("://localhost", "://127.0.0.1", "://[::1]"))
        where = "local Ollama" if self.is_local else f"REMOTE Ollama at {self.base_url}"
        print(f"🤖 Connecting to {where} ({model_name}, temperature={temperature}, seed={seed}, "
              f"max {max_answer_tokens} answer tokens)...")
        if not self.is_local:
            print("   ⚠️ Development only: a GPU server can word answers slightly differently from this computer.\n"
                  "      Reported results and the demo must use the local Ollama (unset TRUSTMED_OLLAMA_URL).")
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            seed=seed,
            num_predict=max_answer_tokens,
            base_url=self.base_url,
        )

        # The system role (fixed rules) is kept separate from the user's question (Section 3.8)
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", (
                "Leaflet Context:\n"
                "{context}\n\n"
                "Question: {question}\n\n"
                "Answer:"
            ))
        ])

    def format_context(self, retrieved_chunks: list[dict]) -> str:
        """
        One header line per passage: medicine, section, page and revision date.
        The passages are deliberately NOT numbered: with "[Passage 2 | ...]" headers the model wrote
        "According to Passage 2, ..." in its answers, which means nothing to a user and which the
        guardrail cannot find in the leaflet. Citations are added by the guardrail instead.
        """
        context_parts = []
        for chunk in retrieved_chunks:
            rev = chunk.get("revision_date", "N/A")
            header = f"[Leaflet: {chunk['medicine']} | {chunk['section']} | Page {chunk['page']} | Rev: {rev}]"
            context_parts.append(f"{header}\n{chunk['content']}")
        return "\n\n".join(context_parts)

    def generate_with_stats(self, question: str, retrieved_chunks: list[dict]) -> dict:
        """
        The answer plus the numbers RQ6 needs, as reported by Ollama itself:
          prompt_tokens / reading_sec : the passages and question the model had to read
          answer_tokens / writing_sec : the answer it wrote, and tokens per second while writing
          total_sec                   : wall-clock time for the whole call
          hit_length_cap              : True if the answer was cut at MAX_ANSWER_TOKENS
          dropped_text                : the unfinished end that was left out of 'answer' in that case, else ""
        """
        chain = self.prompt_template | self.llm
        t0 = time.perf_counter()
        try:
            resp = chain.invoke({"context": self.format_context(retrieved_chunks), "question": question})
        except (ConnectionError, httpx.TransportError) as e:
            hint = ("Is Ollama running on this computer?" if self.is_local else
                    "Is the Colab notebook still running, and is the ngrok link the current one?")
            raise RuntimeError(f"Could not reach Ollama at {self.base_url}. {hint}") from e
        wall = time.perf_counter() - t0
        meta = getattr(resp, "response_metadata", {}) or {}
        answer_tok = meta.get("eval_count") or 0
        write_s = (meta.get("eval_duration") or 0) / NS
        hit_cap = meta.get("done_reason") == "length"
        answer, dropped = drop_unfinished_sentence(resp.content) if hit_cap else (resp.content.strip(), "")
        return {
            "answer": answer,
            "prompt_tokens": meta.get("prompt_eval_count") or 0,
            "answer_tokens": answer_tok,
            "reading_sec": round((meta.get("prompt_eval_duration") or 0) / NS, 1),
            "writing_sec": round(write_s, 1),
            "total_sec": round(wall, 1),
            "writing_speed_tok_per_sec": round(answer_tok / write_s, 2) if write_s else 0,
            "hit_length_cap": hit_cap,
            "dropped_text": dropped,
        }

    def generate_answer(self, question: str, retrieved_chunks: list[dict]) -> str:
        """Just the answer text (used by guardrail.py and smoke_test.py)."""
        return self.generate_with_stats(question, retrieved_chunks)["answer"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Ask one question: retrieve passages, then generate a draft answer.")
    ap.add_argument("--question", default="Can I take Ibuprofen?")
    ap.add_argument("--medicine", default="Ibuprofen", help="limit the search to this leaflet")
    ap.add_argument("--k", type=int, default=3, help="number of passages to retrieve")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # Windows console: allow emoji and Arabic

    retriever = PostgresRetriever()
    generator = MedicalLLM()

    print("\n" + "=" * 70)
    print(f"🔍 Pipeline Test | Medicine: {args.medicine} | k = {args.k}")
    print(f"❓ Question: {args.question}")
    print("=" * 70)

    # 1. Retrieval
    print(f"\n[Step 1] Retrieving the top-{args.k} passages from PostgreSQL...")
    chunks = retriever.retrieve(query=args.question, medicine=args.medicine, top_k=args.k)
    for i, c in enumerate(chunks, 1):
        print(f"   -> Evidence {i}: {c['medicine']} ({c['section']}) | Sim: {c['similarity']}")

    # 2. Generation with Llama 3.2 3B
    print("\n[Step 2] Generating the draft answer...")
    result = generator.generate_with_stats(question=args.question, retrieved_chunks=chunks)

    print("\n" + "=" * 70)
    print("💬 Draft answer (before the guardrail):")
    print("=" * 70)
    print(result["answer"])
    print("=" * 70)
    print(f"⏱️  {result['total_sec']}s total | read {result['prompt_tokens']} tokens in {result['reading_sec']}s | "
          f"wrote {result['answer_tokens']} tokens at {result['writing_speed_tok_per_sec']} tok/s"
          + (" | ⚠️ cut at the length cap" if result["hit_length_cap"] else ""))
