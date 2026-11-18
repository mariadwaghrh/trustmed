
"""
TrustMed - Stage A: Evidence Retrieval.

Supports:
- Original and title-enriched embeddings.
- Exact and HNSW vector search.
- Configurable Top-K and ef_search.
- Optional medicine filtering.
- Complete source metadata.
- Offline embedding generation.
"""

import os
import json
import platform
import subprocess
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import psycopg2
from psycopg2 import sql
from psycopg2.extras import RealDictCursor
from sentence_transformers import SentenceTransformer

try:
    from helpers.config import settings
except ImportError:
    from src.helpers.config import settings


EMBEDDING_COLUMNS = {
    "original": "embedding",
    "enriched": "embedding_enriched",
}

VALID_SEARCH_MODES = {"exact", "hnsw"}


class PostgresRetriever:

    def __init__(
        self,
        embedding_mode=None,
        search_mode=None,
        ef_search=None,
    ):

        self.embedding_mode = (
            embedding_mode
            if embedding_mode is not None
            else settings.EMBEDDING_MODE
        )

        self.search_mode = (
            search_mode
            if search_mode is not None
            else settings.SEARCH_MODE
        )

        self.ef_search = (
            ef_search
            if ef_search is not None
            else settings.HNSW_EF_SEARCH
        )

        self._validate_settings(
            self.embedding_mode,
            self.search_mode,
            self.ef_search,
        )

        self.wsl_ip = None
        self.last_search_info = {}

        print(
            "Loading embedding model:",
            settings.EMBEDDING_MODEL_NAME
        )

        self.embed_model = SentenceTransformer(
            settings.EMBEDDING_MODEL_NAME,
            device="cpu",
            local_files_only=True,
        )

        print("Embedding mode:", self.embedding_mode)
        print("Search mode:", self.search_mode)


    @staticmethod
    def _validate_settings(
        embedding_mode,
        search_mode,
        ef_search,
    ):

        if embedding_mode not in EMBEDDING_COLUMNS:
            raise ValueError(
                "embedding_mode must be original or enriched"
            )

        if search_mode not in VALID_SEARCH_MODES:
            raise ValueError(
                "search_mode must be exact or hnsw"
            )

        if (
            not isinstance(ef_search, int)
            or not 1 <= ef_search <= 1000
        ):
            raise ValueError("Invalid ef_search")


    def _ensure_wsl_postgres(self):

        if platform.system() != "Windows":
            return None

        subprocess.Popen(
            [
                "wsl", "-d", "Ubuntu",
                "-u", "root", "--",
                "bash", "-c",
                "service postgresql start && sleep 300"
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        result = subprocess.run(
            [
                "wsl", "-d", "Ubuntu",
                "--", "hostname", "-I"
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        addresses = result.stdout.strip().split()

        return addresses[0] if addresses else None


    def _connect(self):

        password = (
            os.getenv("TRUSTMED_DB_PASSWORD")
            or settings.DB_PASSWORD
            or os.getenv("PGPASSWORD")
        )

        if not password:
            raise RuntimeError(
                "Set TRUSTMED_DB_PASSWORD before running."
            )

        last_error = None

        for attempt in range(3):

            hosts = [
                os.getenv(
                    "TRUSTMED_DB_HOST",
                    settings.DB_HOST
                ),
                self.wsl_ip,
                "localhost"
            ]

            for host in dict.fromkeys(
                h for h in hosts if h
            ):

                try:
                    return psycopg2.connect(
                        host=host,
                        port=settings.DB_PORT,
                        dbname=settings.DB_NAME,
                        user=settings.DB_USER,
                        password=password,
                        connect_timeout=3,
                    )

                except psycopg2.OperationalError as exc:
                    last_error = exc

            if platform.system() != "Windows":
                break

            if attempt < 2:
                self.wsl_ip = (
                    self._ensure_wsl_postgres()
                )
                time.sleep(2)

        raise RuntimeError(
            "Could not connect to PostgreSQL."
        ) from last_error


    def retrieve(
        self,
        query: str,
        medicine: str = None,
        top_k: int = None,
        *,
        embedding_mode=None,
        search_mode=None,
        ef_search=None,
        explain=False,
    ) -> list[dict]:

        total_start = time.perf_counter()

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        top_k = (
            settings.TOP_K
            if top_k is None
            else top_k
        )

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be positive")

        embedding_mode = (
            self.embedding_mode
            if embedding_mode is None
            else embedding_mode
        )

        search_mode = (
            self.search_mode
            if search_mode is None
            else search_mode
        )

        ef_search = (
            self.ef_search
            if ef_search is None
            else ef_search
        )

        self._validate_settings(
            embedding_mode,
            search_mode,
            ef_search,
        )

        column = sql.Identifier(
            EMBEDDING_COLUMNS[embedding_mode]
        )

        table = sql.Identifier(settings.TABLE_NAME)

        # Generate the query vector exactly once.
        embedding_start = time.perf_counter()

        query_vector = self.embed_model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        vector_text = json.dumps(
            query_vector.tolist()
        )

        embedding_ms = (
            time.perf_counter() - embedding_start
        ) * 1000

        # Optional medicine filter.
        conditions = [
            sql.SQL("{} IS NOT NULL").format(column)
        ]

        params = [vector_text]

        if medicine:

            conditions.append(
                sql.SQL(
                    "LOWER(medicine) = LOWER(%s)"
                )
            )

            params.append(medicine.strip())

        where_clause = sql.SQL(" AND ").join(
            conditions
        )

        # Keep the raw distance operator in ORDER BY
        # so PostgreSQL can use a pgvector HNSW index.
        order_clause = sql.SQL(
            "{} <=> %s::vector"
        ).format(column)

        if search_mode == "exact":
            order_clause += sql.SQL(", id ASC")

        statement = sql.SQL("""
            SELECT
                id,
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
                1 - ({column} <=> %s::vector)
                    AS similarity
            FROM {table}
            WHERE {where_clause}
            ORDER BY {order_clause}
            LIMIT %s
        """).format(
            column=column,
            table=table,
            where_clause=where_clause,
            order_clause=order_clause,
        )

        params.extend([vector_text, top_k])

        conn = self._connect()

        try:

            with conn.cursor(
                cursor_factory=RealDictCursor
            ) as cur:

                cur.execute(
                    "SET TRANSACTION READ ONLY"
                )

                if search_mode == "exact":

                    # Prevent approximate index search.
                    cur.execute(
                        "SET LOCAL enable_indexscan = off"
                    )

                    cur.execute(
                        "SET LOCAL enable_indexonlyscan = off"
                    )

                    cur.execute(
                        "SET LOCAL enable_bitmapscan = off"
                    )

                else:

                    # Encourage vector index usage.
                    cur.execute(
                        "SET LOCAL enable_seqscan = off"
                    )

                    cur.execute(
                        """
                        SELECT set_config(
                            'hnsw.ef_search',
                            %s,
                            true
                        )
                        """,
                        (str(ef_search),)
                    )

                    # Keep filtered ANN behavior explicit.
                    cur.execute(
                        """
                        SELECT set_config(
                            'hnsw.iterative_scan',
                            'off',
                            true
                        )
                        """
                    )

                plan = None

                if explain:

                    cur.execute(
                        sql.SQL(
                            "EXPLAIN (FORMAT JSON) "
                        ) + statement,
                        params,
                    )

                    plan = cur.fetchone()["QUERY PLAN"]

                search_start = time.perf_counter()

                cur.execute(statement, params)

                rows = cur.fetchall()

                search_ms = (
                    time.perf_counter() - search_start
                ) * 1000

                results = []

                for row in rows:

                    item = dict(row)

                    item["similarity"] = float(
                        item["similarity"]
                    )

                    item["revision_date"] = (
                        item["revision_date"] or "unknown"
                    )

                    results.append(item)

            self.last_search_info = {
                "embedding_mode": embedding_mode,
                "search_mode": search_mode,
                "ef_search": (
                    ef_search
                    if search_mode == "hnsw"
                    else None
                ),
                "top_k": top_k,
                "retrieved_count": len(results),
                "embedding_ms": embedding_ms,
                "search_ms": search_ms,
                "total_ms": (
                    time.perf_counter() - total_start
                ) * 1000,
                "plan": plan,
            }

            return results

        finally:
            conn.close()


if __name__ == "__main__":

    retriever = PostgresRetriever()

    question = (
        "What are the side effects of Ramipril?"
    )

    chunks = retriever.retrieve(
        query=question,
        medicine="Ramipril",
        top_k=3,
        explain=True,
    )

    for rank, chunk in enumerate(chunks, 1):

        print(
            f"\nRank {rank} | "
            f"{chunk['medicine']} | "
            f"{chunk['section']} | "
            f"Page {chunk['page']} | "
            f"Similarity: "
            f"{chunk['similarity']:.4f}"
        )

        print(chunk["content"][:200])

    print("\nSearch information:")

    print(
        json.dumps(
            retriever.last_search_info,
            indent=2,
            default=str,
        )
    )