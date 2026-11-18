
"""
TrustMed - Initialize PostgreSQL vector storage.

Creates a fresh corpus with:
- Original embeddings
- Title-enriched embeddings
- Two HNSW indexes
- Complete leaflet metadata

Never truncates or deletes existing corpus data.
"""

import os
import json
import argparse
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import psycopg2

from psycopg2 import sql
from psycopg2.extras import execute_values
from sentence_transformers import SentenceTransformer

from helpers.config import settings
from evaluate_title_enrichment import enriched


ROOT = Path(__file__).resolve().parents[1]

CORPUS_PATH = (
    ROOT / "data" / "medical" / "processed"
    / "trustmed_leaflets_chunks_31.json"
)

EXPECTED_CHUNKS = 837
EXPECTED_PDFS = 31
EMBEDDING_DIM = 384

REQUIRED_FIELDS = {
    "medicine",
    "filename",
    "section",
    "page",
    "page_end",
    "revision_date",
    "pl_number",
    "active_substance",
    "token_count",
    "content",
}


def connect_db():

    password = (
        os.getenv("TRUSTMED_DB_PASSWORD")
        or settings.DB_PASSWORD
        or os.getenv("PGPASSWORD")
    )

    if not password:
        raise RuntimeError(
            "Set TRUSTMED_DB_PASSWORD first."
        )

    return psycopg2.connect(
        host=os.getenv(
            "TRUSTMED_DB_HOST",
            settings.DB_HOST
        ),
        port=settings.DB_PORT,
        dbname=settings.DB_NAME,
        user=settings.DB_USER,
        password=password,
        connect_timeout=5,
    )


def load_corpus():

    chunks = json.loads(
        CORPUS_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    if len(chunks) != EXPECTED_CHUNKS:
        raise ValueError(
            f"Expected {EXPECTED_CHUNKS} chunks"
        )

    for chunk in chunks:

        if not REQUIRED_FIELDS.issubset(chunk):
            raise ValueError(
                "Missing corpus metadata"
            )

        if not chunk["content"].strip():
            raise ValueError("Empty chunk")

        if not chunk["medicine"].strip():
            raise ValueError("Missing medicine")

    filenames = {
        c["filename"] for c in chunks
    }

    if len(filenames) != EXPECTED_PDFS:
        raise ValueError(
            f"Expected {EXPECTED_PDFS} PDFs"
        )

    raw_dir = Path(settings.RAW_DATA_DIR)

    raw_files = {
        p.name for p in raw_dir.glob("*.pdf")
    }

    if filenames != raw_files:
        raise ValueError(
            "Corpus and raw PDF filenames differ"
        )

    print("Corpus validation passed.")
    print("Chunks:", len(chunks))
    print("PDFs:", len(filenames))

    return chunks


def build_vectors(chunks):

    model = SentenceTransformer(
        settings.EMBEDDING_MODEL_NAME,
        device="cpu",
        local_files_only=True,
    )

    original_texts = [
        c["content"] for c in chunks
    ]

    enriched_texts = [
        enriched(c) for c in chunks
    ]

    limit = min(
        settings.MAX_TOKEN_LIMIT,
        model.max_seq_length,
    )

    vectors = {}

    for name, texts in [
        ("original", original_texts),
        ("enriched", enriched_texts),
    ]:

        lengths = [
            len(
                model.tokenizer(
                    text,
                    add_special_tokens=True,
                    truncation=False,
                )["input_ids"]
            )
            for text in texts
        ]

        print(
            name,
            "| Max tokens:",
            max(lengths)
        )

        if any(n > limit for n in lengths):
            raise ValueError(
                f"{name}: token limit exceeded"
            )

        matrix = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        if matrix.shape != (
            len(chunks),
            EMBEDDING_DIM
        ):
            raise ValueError(
                f"Invalid dimensions: {matrix.shape}"
            )

        if not np.isfinite(matrix).all():
            raise ValueError(
                "Non-finite embedding values"
            )

        if not np.allclose(
            np.linalg.norm(matrix, axis=1),
            1.0,
            atol=1e-5,
        ):
            raise ValueError(
                "Normalization failed"
            )

        vectors[name] = matrix

    return (
        vectors["original"],
        vectors["enriched"]
    )


def table_exists(cur):

    cur.execute("""
        SELECT to_regclass(
            'public.leaflet_chunks'
        )
    """)

    return cur.fetchone()[0] is not None


def report_status(cur):

    if not table_exists(cur):

        print("leaflet_chunks does not exist.")
        return False

    cur.execute("""
        SELECT
            COUNT(*),
            COUNT(DISTINCT filename),
            COUNT(embedding)
        FROM public.leaflet_chunks
    """)

    total, pdfs, original_count = cur.fetchone()

    cur.execute("""
        SELECT EXISTS (
            SELECT 1
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = 'leaflet_chunks'
              AND column_name = 'embedding_enriched'
        )
    """)

    has_enriched = cur.fetchone()[0]

    enriched_count = 0

    if has_enriched:

        cur.execute("""
            SELECT COUNT(embedding_enriched)
            FROM public.leaflet_chunks
        """)

        enriched_count = cur.fetchone()[0]

    print("\nDatabase status:")
    print("Chunks:", total)
    print("PDFs:", pdfs)
    print("Original embeddings:", original_count)
    print("Enriched embeddings:", enriched_count)

    return total > 0


def initialize_database(
    conn,
    chunks,
    original_vectors,
    enriched_vectors,
):

    with conn.cursor() as cur:

        cur.execute("""
            CREATE EXTENSION IF NOT EXISTS vector
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS
            public.leaflet_chunks (
                id SERIAL PRIMARY KEY,
                medicine VARCHAR(255) NOT NULL,
                filename VARCHAR(255),
                section VARCHAR(100),
                page INTEGER,
                page_end INTEGER,
                revision_date VARCHAR(50),
                pl_number VARCHAR(255),
                active_substance TEXT,
                token_count INTEGER,
                content TEXT NOT NULL,
                embedding vector(384),
                embedding_enriched vector(384)
            )
        """)

        cur.execute("""
            LOCK TABLE public.leaflet_chunks
            IN ACCESS EXCLUSIVE MODE
        """)

        cur.execute("""
            SELECT COUNT(*)
            FROM public.leaflet_chunks
        """)

        if cur.fetchone()[0] != 0:

            raise RuntimeError(
                "Existing data detected. "
                "Initialization cancelled."
            )

        cur.execute("""
            ALTER TABLE public.leaflet_chunks
            ADD COLUMN IF NOT EXISTS
            embedding_enriched vector(384)
        """)

        rows = []

        for i, c in enumerate(chunks):

            rows.append((
                c["medicine"],
                c["filename"],
                c["section"],
                c["page"],
                c["page_end"],
                c["revision_date"],
                c["pl_number"],
                c["active_substance"],
                c["token_count"],
                c["content"],
                json.dumps(
                    original_vectors[i].tolist()
                ),
                json.dumps(
                    enriched_vectors[i].tolist()
                ),
            ))

        execute_values(
            cur,
            """
            INSERT INTO public.leaflet_chunks (
                medicine,
                filename,
                section,
                page,
                page_end,
                revision_date,
                pl_number,
                active_substance,
                token_count,
                content,
                embedding,
                embedding_enriched
            )
            VALUES %s
            """,
            rows,
            template=(
                "(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,"
                "%s::vector,%s::vector)"
            ),
            page_size=100,
        )

        indexes = [
            (
                "idx_leaflet_hnsw",
                "embedding"
            ),
            (
                "idx_leaflet_enriched_hnsw",
                "embedding_enriched"
            ),
        ]

        for index_name, column in indexes:

            cur.execute(
                sql.SQL("""
                    CREATE INDEX IF NOT EXISTS {}
                    ON public.leaflet_chunks
                    USING hnsw (
                        {} vector_cosine_ops
                    )
                    WITH (
                        m = 16,
                        ef_construction = 64
                    )
                """).format(
                    sql.Identifier(index_name),
                    sql.Identifier(column),
                )
            )

        cur.execute("""
            SELECT
                COUNT(*),
                COUNT(DISTINCT filename),
                COUNT(embedding),
                COUNT(embedding_enriched)
            FROM public.leaflet_chunks
        """)

        actual = cur.fetchone()

        expected = (
            EXPECTED_CHUNKS,
            EXPECTED_PDFS,
            EXPECTED_CHUNKS,
            EXPECTED_CHUNKS,
        )

        if actual != expected:
            raise ValueError(
                f"Validation failed: {actual}"
            )

        cur.execute("""
            ANALYZE public.leaflet_chunks
        """)


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--initialize",
        action="store_true",
        help="Initialize an empty database."
    )

    args = parser.parse_args()

    chunks = load_corpus()

    conn = connect_db()

    try:

        with conn.cursor() as cur:

            cur.execute(
                "SET TRANSACTION READ ONLY"
            )

            has_data = report_status(cur)

        conn.rollback()

        if not args.initialize:

            print("\nRead-only check completed.")
            print("No database changes.")
            return

        if has_data:

            raise RuntimeError(
                "Database already contains data. "
                "No rows will be deleted or replaced."
            )

        original_vectors, enriched_vectors = (
            build_vectors(chunks)
        )

        initialize_database(
            conn,
            chunks,
            original_vectors,
            enriched_vectors,
        )

        conn.commit()

        print("\nInitialization successful.")

        with conn.cursor() as cur:
            report_status(cur)

    except Exception:

        conn.rollback()
        raise

    finally:
        conn.close()


if __name__ == "__main__":
    main()
