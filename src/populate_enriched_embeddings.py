
"""
TrustMed - Populate title-enriched embeddings.

Preserves original chunks, metadata and embeddings.
Uses the same enrichment method as the pilot evaluation.
"""

import os
import getpass
import hashlib
import json
from pathlib import Path
from collections import Counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values
from sentence_transformers import SentenceTransformer

from evaluate_title_enrichment import enriched, MODEL


EXPECTED_CHUNKS = 837
EXPECTED_PDFS = 31
EMBEDDING_DIM = 384
MAX_TOKEN_LIMIT = 256

ROOT = Path(__file__).resolve().parents[1]

CORPUS_PATH = (
    ROOT / "data/medical/processed/"
    "trustmed_leaflets_chunks_31.json"
)

DB_FIELDS = """
    id, medicine, filename, section, page,
    page_end, token_count, revision_date,
    pl_number, active_substance, content,
    embedding::text AS original_embedding
"""

CORPUS_FIELDS = [
    "medicine",
    "filename",
    "section",
    "page",
    "page_end",
    "token_count",
    "revision_date",
    "pl_number",
    "active_substance",
    "content",
]


def connect_db():
    password = os.getenv("TRUSTMED_DB_PASSWORD")

    if not password:
        password = getpass.getpass(
            "PostgreSQL password: "
        )

    return psycopg2.connect(
        dbname=os.getenv("TRUSTMED_DB_NAME", "trustmed_db"),
        user=os.getenv("TRUSTMED_DB_USER", "postgres"),
        host=os.getenv("TRUSTMED_DB_HOST", "127.0.0.1"),
        port=os.getenv("TRUSTMED_DB_PORT", "5432"),
        password=password,
    )


def fetch_chunks(cur):
    cur.execute(f"""
        SELECT {DB_FIELDS}
        FROM leaflet_chunks
        ORDER BY id
    """)

    return [dict(row) for row in cur.fetchall()]


def fingerprint(rows):
    raw = json.dumps(
        rows,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


def corpus_signature(row):
    return tuple(row[field] for field in CORPUS_FIELDS)


def validate_corpus(rows):

    if len(rows) != EXPECTED_CHUNKS:
        raise ValueError("Unexpected chunk count")

    if len({r["filename"] for r in rows}) != EXPECTED_PDFS:
        raise ValueError("Unexpected PDF count")

    for row in rows:
        if not row["content"].strip():
            raise ValueError("Empty chunk")

        if not row["medicine"].strip():
            raise ValueError("Missing medicine name")

        if row["original_embedding"] is None:
            raise ValueError("Missing original embedding")

    snapshot = json.loads(
        CORPUS_PATH.read_text(encoding="utf-8-sig")
    )

    db_signatures = Counter(
        corpus_signature(row) for row in rows
    )

    file_signatures = Counter(
        corpus_signature(row) for row in snapshot
    )

    if db_signatures != file_signatures:
        raise ValueError(
            "Database differs from evaluated corpus snapshot"
        )

    print("Corpus validation passed.")
    print("Chunks:", len(rows))
    print("PDFs:", len({r["filename"] for r in rows}))


def build_embeddings(rows):

    print("\nLoading local embedding model...")

    model = SentenceTransformer(
        MODEL,
        device="cpu",
        local_files_only=True
    )

    texts = [enriched(row) for row in rows]

    lengths = [
        len(
            model.tokenizer(
                text,
                add_special_tokens=True,
                truncation=False
            )["input_ids"]
        )
        for text in texts
    ]

    limit = min(
        MAX_TOKEN_LIMIT,
        model.max_seq_length
    )

    print("Maximum token count:", max(lengths))
    print("Token limit:", limit)

    if any(n > limit for n in lengths):
        raise ValueError(
            "Token limit exceeded. No database changes."
        )

    print("\nGenerating enriched embeddings...")

    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    if vectors.shape != (
        EXPECTED_CHUNKS,
        EMBEDDING_DIM
    ):
        raise ValueError(
            f"Unexpected shape: {vectors.shape}"
        )

    if not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding values")

    if not np.allclose(
        np.linalg.norm(vectors, axis=1),
        1.0,
        atol=1e-5
    ):
        raise ValueError("Embedding normalization failed")

    print("Embedding shape:", vectors.shape)

    return vectors


def main():

    conn = connect_db()

    try:

        with conn.cursor(
            cursor_factory=RealDictCursor
        ) as cur:

            rows = fetch_chunks(cur)
            validate_corpus(rows)

        original_hash = fingerprint(rows)

        # End the read transaction before model inference.
        conn.rollback()

        vectors = build_embeddings(rows)

        with conn.cursor(
            cursor_factory=RealDictCursor
        ) as cur:

            # Prevent concurrent writes during migration.
            cur.execute("""
                LOCK TABLE leaflet_chunks
                IN SHARE ROW EXCLUSIVE MODE
            """)

            current_rows = fetch_chunks(cur)

            if fingerprint(current_rows) != original_hash:
                raise RuntimeError(
                    "Database changed during embedding generation"
                )

            print("\nAdding enriched embedding column...")

            cur.execute("""
                ALTER TABLE leaflet_chunks
                ADD COLUMN IF NOT EXISTS
                embedding_enriched vector(384)
            """)

            values = [
                (
                    row["id"],
                    json.dumps(vector.tolist())
                )
                for row, vector in zip(rows, vectors)
            ]

            execute_values(
                cur,
                """
                UPDATE leaflet_chunks AS c
                SET embedding_enriched =
                    v.embedding::vector(384)
                FROM (VALUES %s) AS v(id, embedding)
                WHERE c.id = v.id
                """,
                values,
                page_size=100
            )

            print("Creating enriched HNSW index...")

            cur.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_leaflet_enriched_hnsw
                ON leaflet_chunks
                USING hnsw (
                    embedding_enriched vector_cosine_ops
                )
                WITH (
                    m = 16,
                    ef_construction = 64
                )
            """)

            cur.execute("""
                SELECT
                    COUNT(*) AS total_chunks,
                    COUNT(DISTINCT filename) AS total_pdfs,
                    COUNT(embedding) AS original_embeddings,
                    COUNT(embedding_enriched)
                        AS enriched_embeddings
                FROM leaflet_chunks
            """)

            result = dict(cur.fetchone())

            expected = {
                "total_chunks": EXPECTED_CHUNKS,
                "total_pdfs": EXPECTED_PDFS,
                "original_embeddings": EXPECTED_CHUNKS,
                "enriched_embeddings": EXPECTED_CHUNKS,
            }

            if result != expected:
                raise ValueError(
                    f"Final validation failed: {result}"
                )

            if fingerprint(fetch_chunks(cur)) != original_hash:
                raise ValueError(
                    "Original data integrity check failed"
                )

            cur.execute("ANALYZE leaflet_chunks")

        conn.commit()

        print("\n SUCCESS")
        print(json.dumps(result, indent=2))
        print("Original content and embeddings unchanged.")
        print("Original SHA-256:", original_hash)
        print("Enriched embeddings stored successfully.")

    except Exception:

        conn.rollback()

        print("\nFAILED: Database transaction rolled back.")

        raise

    finally:
        conn.close()


if __name__ == "__main__":
    main()
