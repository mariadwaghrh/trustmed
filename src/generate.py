# D:\Trustmed\src\llm.py
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from retrieval import PostgresRetriever

class MedicalLLM:
    def __init__(self, model_name: str = "llama3.2:3b", temperature: float = 0.0):
        print(f"🤖 Connecting to local Ollama ({model_name})...")
        self.llm = ChatOllama(model=model_name, temperature=temperature)

        # فصل دور النظام (System) عن مدخلات المستخدم (Human) لـ Llama 3.2
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", (
                "You are a clinical pharmacist AI for the TrustMed medication guidance system. "
                "Answer the patient's question directly, clearly, and safely based on the provided leaflet excerpts. "
                "Explicitly cite the relevant dosage, frequency, warnings, or contraindications found in the text."
            )),
            ("human", (
                "Here are the relevant excerpts from the official Patient Information Leaflet:\n\n"
                "{context}\n\n"
                "Patient Question: {question}\n\n"
                "Clinical Pharmacist Guidance:"
            ))
        ])

    def format_context(self, retrieved_chunks: list[dict]) -> str:
        context_parts = []
        for idx, chunk in enumerate(retrieved_chunks, 1):
            header = f"[Source {idx}: {chunk['medicine']} | {chunk['section']} (Page {chunk['page']})]"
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

    print("\n" + "="*70)
    print(f"🔍 Pipeline Test | Medicine: {medicine}")
    print(f"❓ Question: {question}")
    print("="*70)

    # 1. الاسترجاع
    print("\n[Step 1] Retrieving top-3 evidence chunks from PostgreSQL...")
    chunks = retriever.retrieve(query=question, medicine=medicine, top_k=3)
    for i, c in enumerate(chunks, 1):
        print(f"   -> Evidence {i}: {c['medicine']} ({c['section']}) | Sim: {c['similarity']}")

    # 2. التوليد عبر Llama 3.2
    print("\n[Step 2] Generating clinical answer via Llama 3.2:3b...")
    answer = generator.generate_answer(question=question, retrieved_chunks=chunks)

    print("\n" + "="*70)
    print("💬 Generated Clinical Answer:")
    print("="*70)
    print(answer)
    print("="*70)