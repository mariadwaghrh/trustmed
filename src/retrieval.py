# D:\Trustmed\src\retrieval.py
import os
import subprocess
import time
import psycopg2
from sentence_transformers import SentenceTransformer

try:
    from helpers.config import settings
    DB_NAME = getattr(settings, "DB_NAME", "trustmed_db")
    DB_USER = getattr(settings, "DB_USER", "postgres")
    DB_PASSWORD = getattr(settings, "DB_PASSWORD", "")
    DB_HOST = getattr(settings, "DB_HOST", "127.0.0.1")
    DB_PORT = getattr(settings, "DB_PORT", 5432)
    TABLE_NAME = getattr(settings, "TABLE_NAME", "leaflet_chunks")
    EMBEDDING_MODEL_NAME = getattr(settings, "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    TOP_K = getattr(settings, "TOP_K", 3)
    EMBEDDING_VARIANT = getattr(settings, "EMBEDDING_VARIANT", "original")
except Exception:
    DB_NAME = "trustmed_db"
    DB_USER = "postgres"
    DB_PASSWORD = os.environ.get("TRUSTMED_DB_PASSWORD", "")
    DB_HOST = "127.0.0.1"
    DB_PORT = 5432
    TABLE_NAME = "leaflet_chunks"
    EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    TOP_K = 3
    EMBEDDING_VARIANT = "original"

# Search variant -> embedding column (both columns are filled by populate_postgres.py)
EMBEDDING_COLUMNS = {"original": "embedding", "titled": "embedding_titled"}

# The revision date is now read from the leaflet itself during ingestion and stored in the revision_date column
# (instead of the hand-written dictionary that used to be here).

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
        # _ensure_wsl_postgres keeps WSL awake for only 5 minutes (sleep 300). After that WSL can shut
        # down and take PostgreSQL with it, which broke runs longer than 5 minutes. So if no host
        # answers, start PostgreSQL again and retry, instead of failing.
        for attempt in range(3):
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
            if attempt < 2:
                print("   (PostgreSQL not answering: starting it again in WSL...)")
                self.wsl_ip = self._ensure_wsl_postgres()
                time.sleep(5)
        raise RuntimeError("Could not connect to PostgreSQL in WSL or localhost.")

    def retrieve(self, query: str, medicine: str = None, top_k: int = None, variant: str = None,
                 exact: bool = False, ef_search: int = None) -> list[dict]:
        """
        The top_k chunks closest to the question.
        variant: "original" searches the chunk embeddings, "titled" the embeddings made with the medicine and
        section title on top (see config.EMBEDDING_VARIANT). Both return the same original chunk text.
        exact: True compares the question with every chunk (no HNSW index), the baseline of Section 3.6.
        ef_search: HNSW candidate list size for this query (pgvector default 40; Section 3.6 sweeps 40, 80, 160).
        """
        top_k = top_k or TOP_K
        variant = variant or EMBEDDING_VARIANT
        if variant not in EMBEDDING_COLUMNS:
            raise ValueError(f"variant must be one of {list(EMBEDDING_COLUMNS)}, not {variant!r}")
        column = EMBEDDING_COLUMNS[variant]
        query_vec = self.embed_model.encode(query, normalize_embeddings=True).tolist()

        conn = self._connect()
        cur = conn.cursor()
        # SET LOCAL lasts only for this transaction, so it never changes other queries
        if exact:
            cur.execute("SET LOCAL enable_indexscan = off;")   # forces a full scan: exact nearest neighbours
        elif ef_search:
            cur.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)};")

        if medicine:
            sql = f"""
                SELECT id, medicine, section, page, content, revision_date,
                       1 - ({column} <=> %s::vector) AS similarity
                FROM {TABLE_NAME}
                WHERE LOWER(medicine) LIKE LOWER(%s)
                ORDER BY {column} <=> %s::vector
                LIMIT %s;
            """
            cur.execute(sql, (query_vec, f"%{medicine}%", query_vec, top_k))
        else:
            sql = f"""
                SELECT id, medicine, section, page, content, revision_date,
                       1 - ({column} <=> %s::vector) AS similarity
                FROM {TABLE_NAME}
                ORDER BY {column} <=> %s::vector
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
                "revision_date": r[5] or "unknown",
                "content": r[4],
                "similarity": round(float(r[6]), 4)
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

        # Retrieve the top 3 chunks, as in the proposal (TOP_K = 3)
        results = retriever.retrieve(query=case["query"], medicine=case["medicine"], top_k=3)

        for idx, res in enumerate(results, 1):
            print(f"[{idx}] {res['medicine']} | {res['section']} (Page {res['page']}) | Cosine Similarity: {res['similarity']}")
            print(f"    Full Chunk: {res['content']}\n")