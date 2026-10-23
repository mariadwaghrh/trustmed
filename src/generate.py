# D:\Trustmed\src\generate.py
import os
import sys
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from helpers.config import settings
except ImportError:
    from src.helpers.config import settings

from retrieval import PostgresRetriever

# البرومبت المقيد المعتمد حرفياً في المقترح (Section 3.8)
SYSTEM_PROMPT = (
    "You are a medication information assistant. Answer the question "
    "using ONLY the provided leaflet context. If the context does not "
    "contain enough information to answer, say that the evidence is "
    "insufficient. Do not add information from outside the context."
)


class MedicalLLM:
    def __init__(
        self,
        model_name: str = settings.LLM_MODEL_NAME,
        temperature: float = 0.0,
        seed: int = 42
    ):
        print(f"🤖 Connecting to local Ollama ({model_name}, temperature={temperature}, seed={seed})...")
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            seed=seed
        )

        # فصل دور النظام (System) المقيد عن مدخلات المستخدم (Human) حسب القسم 3.8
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
        context_parts = []
        for idx, chunk in enumerate(retrieved_chunks, 1):
            rev = chunk.get("revision_date", "N/A")
            header = f"[Passage {idx} | Medicine: {chunk['medicine']} | {chunk['section']} | Page {chunk['page']} | Rev: {rev}]"
            context_parts.append(f"{header}\n{chunk['content']}")
        return "\n\n".join(context_parts)

    def generate_answer(self, question: str, retrieved_chunks: list[dict]) -> str:
        context_text = self.format_context(retrieved_chunks)
        chain = self.prompt_template | self.llm
        response = chain.invoke({"context": context_text, "question": question})
        return response.content.strip()


if __name__ == "__main__":
    retriever = PostgresRetriever()
    generator = MedicalLLM()

    question = "Can I take Ibuprofen if I have a stomach ulcer?"
    medicine = "Ibuprofen"

    print("\n" + "=" * 70)
    print(f"🔍 Pipeline Test | Medicine: {medicine}")
    print(f"❓ Question: {question}")
    print("=" * 70)

    # 1. الاسترجاع
    print("\n[Step 1] Retrieving top-3 evidence chunks from PostgreSQL...")
    chunks = retriever.retrieve(query=question, medicine=medicine, top_k=3)
    for i, c in enumerate(chunks, 1):
        print(f"   -> Evidence {i}: {c['medicine']} ({c['section']}) | Sim: {c['similarity']}")

    # 2. التوليد عبر Llama 3.2
    print("\n[Step 2] Generating clinical answer via Llama 3.2:3b...")
    answer = generator.generate_answer(question=question, retrieved_chunks=chunks)

    print("\n" + "=" * 70)
    print("💬 Generated Clinical Answer:")
    print("=" * 70)
    print(answer)
    print("=" * 70)