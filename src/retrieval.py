# D:\Trustmed\src\retrieval.py
import subprocess
import psycopg2
from sentence_transformers import SentenceTransformer

try:
    from helpers.config import settings
    DB_NAME = getattr(settings, "DB_NAME", "trustmed_db")
    DB_USER = getattr(settings, "DB_USER", "postgres")
    DB_PASSWORD = getattr(settings, "DB_PASSWORD", "trustmed123")
    DB_HOST = getattr(settings, "DB_HOST", "127.0.0.1")
    DB_PORT = getattr(settings, "DB_PORT", 5432)
    TABLE_NAME = getattr(settings, "TABLE_NAME", "leaflet_chunks")
    EMBEDDING_MODEL_NAME = getattr(settings, "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    TOP_K = getattr(settings, "TOP_K", 3)
except Exception:
    DB_NAME = "trustmed_db"
    DB_USER = "postgres"
    DB_PASSWORD = "trustmed123"
    DB_HOST = "127.0.0.1"
    DB_PORT = 5432
    TABLE_NAME = "leaflet_chunks"
    EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    TOP_K = 3

# تواريخ مراجعة النشرات الرسمية المستخرجة من القسم السادس لكل نشرة (Section 3.3.2 & Figure 3.1)
LEAFLET_REVISIONS = {
    "Amoxicillin 1": "02/2025",
    "Amoxicillin 2": "10/2025",
    "Atorvastatin 1": "10/2024",
    "Atorvastatin 2": "10/2025",
    "Cetirizine": "02/2024",
    "Ciprofloxacin": "03/2026",
    "Ibuprofen 1": "10/2025",
    "Ibuprofen 2": "10/2024",
    "Metformin 1": "03/2025",
    "Metformin 2": "09/2022",
    "Omeprazole": "11/2025",
    "Paracetamol 1": "07/2025",
    "Paracetamol 2": "01/2025",
    "Ramipril 1": "07/2026",
    "Ramipril 2": "10/2025",
    "Salbutamol": "01/2026",
    "Sertraline 1": "06/2026",
    "Sertraline 2": "07/2025",
    "Warfarin 1": "04/2026",
    "Warfarin 2": "12/2021",
}

class PostgresRetriever:
    def __init__(self):
        self.wsl_ip = self._ensure_wsl_postgres()
        print(f"🧠 Loading embedding model ({EMBEDDING_MODEL_NAME})...")
        self.embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    def _ensure_wsl_postgres(self) -> str:
        subprocess.Popen(
            ["wsl", "-d", "Ubuntu", "-u", "root", "--", "bash", "-c", "service postgresql start && sleep 300"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        res = subprocess.run(
            ["wsl", "-d", "Ubuntu", "--", "bash", "-c", "hostname -I | awk '{print $1}'"],
            capture_output=True, text=True
        )
        detected_ip = res.stdout.strip()
        return detected_ip if detected_ip else DB_HOST

    def _connect(self):
        for host_candidate in [self.wsl_ip, DB_HOST, "localhost"]:
            try:
                return psycopg2.connect(
                    host=host_candidate,
                    port=DB_PORT,
                    dbname=DB_NAME,
                    user=DB_USER,
                    password=DB_PASSWORD,
                    connect_timeout=3
                )
            except Exception:
                continue
        raise RuntimeError("Could not connect to PostgreSQL in WSL or localhost.")

    def retrieve(self, query: str, medicine: str = None, top_k: int = None) -> list[dict]:
        top_k = top_k or TOP_K
        query_vec = self.embed_model.encode(query, normalize_embeddings=True).tolist()

        conn = self._connect()
        cur = conn.cursor()

        if medicine:
            sql = f"""
                SELECT id, medicine, section, page, content,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM {TABLE_NAME}
                WHERE LOWER(medicine) LIKE LOWER(%s)
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
            """
            cur.execute(sql, (query_vec, f"%{medicine}%", query_vec, top_k))
        else:
            sql = f"""
                SELECT id, medicine, section, page, content,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM {TABLE_NAME}
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
            """
            cur.execute(sql, (query_vec, query_vec, top_k))

        rows = cur.fetchall()
        cur.close()
        conn.close()

        return [
            {
                "id": r[0],
                "medicine": r[1],
                "section": r[2],
                "page": r[3],
                "revision_date": LEAFLET_REVISIONS.get(r[1], "2025"),
                "content": r[4],
                "similarity": round(float(r[5]), 4)
            }
            for r in rows
        ]

if __name__ == "__main__":
    retriever = PostgresRetriever()

    test_cases = [
        {
            "query": "What is the maximum daily dose of Paracetamol for adults?",
            "medicine": "Paracetamol"
        },
        {
            "query": "What foods or drinks should I avoid while taking Warfarin?",
            "medicine": "Warfarin"
        },
        {
            "query": "Can I take Ibuprofen if I have a stomach ulcer?",
            "medicine": "Ibuprofen"
        }
    ]

    for case in test_cases:
        print("\n" + "="*75)
        print(f"🔍 Question: '{case['query']}' | Medicine: {case['medicine']}")
        print("="*75)

        # استرجاع أعلى 3 قطع حسب المقترح (TOP_K = 3)
        results = retriever.retrieve(query=case["query"], medicine=case["medicine"], top_k=3)

        for idx, res in enumerate(results, 1):
            print(f"[{idx}] {res['medicine']} | {res['section']} (Page {res['page']}) | Cosine Similarity: {res['similarity']}")
            print(f"    Full Chunk: {res['content']}\n")