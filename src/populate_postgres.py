import os
import time
import json
import subprocess
import sys
import psycopg2
from pgvector.psycopg2 import register_vector
from langchain_community.embeddings import HuggingFaceEmbeddings

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from helpers.config import settings, titled_text

# 1. Start PostgreSQL in WSL and keep the session alive while the script runs
print("🔧 Starting PostgreSQL in WSL and keeping session alive...")
wsl_cmd = (
    "grep -q \"^listen_addresses = '\\*'\" /etc/postgresql/16/main/postgresql.conf || "
    "echo \"listen_addresses = '*'\" >> /etc/postgresql/16/main/postgresql.conf; "
    "grep -q '0.0.0.0/0' /etc/postgresql/16/main/pg_hba.conf || "
    "echo 'host all all 0.0.0.0/0 md5' >> /etc/postgresql/16/main/pg_hba.conf; "
    # Only add the IPv6 rule once (it used to be appended again on every run)
    "grep -q '::0/0' /etc/postgresql/16/main/pg_hba.conf || "
    "echo 'host all all ::0/0 md5' >> /etc/postgresql/16/main/pg_hba.conf; "
    "service postgresql restart && sleep 300"
)
wsl_process = subprocess.Popen(["wsl", "-u", "root", "bash", "-c", wsl_cmd])

# Wait 4 seconds for the database server to finish starting
time.sleep(4)

wsl_ip = subprocess.check_output(["wsl", "hostname", "-I"]).decode("utf-8").strip().split()[0]
print(f"🌐 WSL IP detected: {wsl_ip}")

DB_PORT = "5432"
DB_NAME = "trustmed_db"
DB_USER = "postgres"
DB_PASS = settings.DB_PASSWORD   # from .env (never in the code)

# 2. Read the JSON file of extracted chunks
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
json_path_1 = os.path.join(BASE_DIR, "data", "medical", "processed", "trustmed_leaflets_chunks.json")
json_path_2 = os.path.join(BASE_DIR, "data", "processed", "trustmed_leaflets_chunks.json")
JSON_PATH = json_path_1 if os.path.exists(json_path_1) else json_path_2

print(f"📖 Reading chunks from: {JSON_PATH}")
with open(JSON_PATH, "r", encoding="utf-8") as f:
    chunks_data = json.load(f)
print(f"Loaded {len(chunks_data)} chunks.")

# 3. Load the embedding model (all-MiniLM-L6-v2)
print("🧠 Loading embedding model (all-MiniLM-L6-v2)...")
embed_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

# 4. Connect to the database (try the WSL IP, then localhost)
print("🔌 Connecting to PostgreSQL...")
conn = None
# The server was just restarted in WSL and can take a while to accept connections,
# so keep trying for up to ~45 seconds instead of giving up after one attempt.
for attempt in range(1, 10):
    for host_candidate in [wsl_ip, "127.0.0.1", "localhost"]:
        try:
            conn = psycopg2.connect(
                host=host_candidate,
                port=DB_PORT,
                dbname=DB_NAME,
                user=DB_USER,
                password=DB_PASS,
                connect_timeout=5
            )
            print(f"✅ Connected successfully via host: {host_candidate}")
            break
        except Exception as e:
            print(f"   (Attempt {attempt}, tried {host_candidate}: {str(e).strip().splitlines()[0]})")
    if conn is not None:
        break
    time.sleep(5)

if conn is None:
    wsl_process.terminate()
    raise RuntimeError("Could not connect to PostgreSQL.")

register_vector(conn)
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS leaflet_chunks (
    id SERIAL PRIMARY KEY,
    medicine VARCHAR(255) NOT NULL,
    filename VARCHAR(255),
    section VARCHAR(100),
    page INTEGER,
    token_count INTEGER,
    content TEXT NOT NULL,
    embedding vector(384)
);
""")
# New columns from the new ingestion (added if the table already existed)
cur.execute("ALTER TABLE leaflet_chunks ADD COLUMN IF NOT EXISTS page_end INTEGER;")
cur.execute("ALTER TABLE leaflet_chunks ADD COLUMN IF NOT EXISTS revision_date VARCHAR(30);")
# Licence number and active substance from manifest.csv (for the citation, §3.3.2)
cur.execute("ALTER TABLE leaflet_chunks ADD COLUMN IF NOT EXISTS pl_number VARCHAR(40);")
cur.execute("ALTER TABLE leaflet_chunks ADD COLUMN IF NOT EXISTS active_substance VARCHAR(120);")
# Second embedding of the same chunk with its medicine and section title on top (Hala's title enrichment).
# The chunk text itself is unchanged; config.EMBEDDING_VARIANT chooses which embedding search uses.
cur.execute("ALTER TABLE leaflet_chunks ADD COLUMN IF NOT EXISTS embedding_titled vector(384);")

cur.execute("""
CREATE INDEX IF NOT EXISTS idx_leaflet_hnsw
ON leaflet_chunks
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
""")
cur.execute("""
CREATE INDEX IF NOT EXISTS idx_leaflet_hnsw_titled
ON leaflet_chunks
USING hnsw (embedding_titled vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
""")

conn.commit()
print("✅ Table 'leaflet_chunks' and HNSW index are ready!")

# 5. Compute the embeddings first, then replace the old rows in ONE transaction:
#    TRUNCATE + INSERT are committed together. If anything fails (e.g. a value too long for its
#    column, which happened in November 2026), everything is rolled back and the old rows stay,
#    instead of leaving the system with an empty table.
print(f"🚀 Computing embeddings and inserting {len(chunks_data)} chunks into PostgreSQL...")
texts_to_embed = [item["content"] for item in chunks_data]
vectors = embed_model.embed_documents(texts_to_embed)
titled_texts = [titled_text(item) for item in chunks_data]
titled_lengths = [len(embed_model.client.tokenizer(t)["input_ids"]) for t in titled_texts]
if max(titled_lengths) > 256:
    wsl_process.terminate()
    raise ValueError(f"A titled chunk is {max(titled_lengths)} tokens; the embedding model reads 256 at most.")
vectors_titled = embed_model.embed_documents(titled_texts)

insert_query = """
INSERT INTO leaflet_chunks (medicine, filename, section, page, page_end, revision_date, pl_number, active_substance, token_count, content, embedding, embedding_titled)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
"""

records_to_insert = [
    (
        item["medicine"],
        item["filename"],
        item["section"],
        item["page"],
        item.get("page_end", item["page"]),
        item.get("revision_date", "unknown"),
        item.get("pl_number", ""),
        item.get("active_substance", ""),
        item["token_count"],
        item["content"],
        vectors[i],
        vectors_titled[i],
    )
    for i, item in enumerate(chunks_data)
]

try:
    cur.execute("TRUNCATE TABLE leaflet_chunks RESTART IDENTITY;")
    cur.executemany(insert_query, records_to_insert)
    conn.commit()
except Exception:
    conn.rollback()
    wsl_process.terminate()
    print("❌ Insert failed: nothing was changed in the database (the old rows are still there).")
    raise
print(f"🎉 SUCCESS! Inserted {len(records_to_insert)} records into PostgreSQL with pgvector.")

# 6. Try one search query directly
print("\n--- Running Test Similarity Search via pgvector ---")
test_query = "What is the maximum daily dose of Paracetamol for adults?"
query_vector = embed_model.embed_query(test_query)

search_sql = """
SELECT medicine, section, page, content, (embedding <=> %s::vector) AS distance
FROM leaflet_chunks
ORDER BY distance ASC
LIMIT 3;
"""
cur.execute(search_sql, (query_vector,))
results = cur.fetchall()

for idx, (med, sec, pg, content, dist) in enumerate(results, 1):
    print(f"[{idx}] {med} ({sec}, Page {pg}) - Distance: {dist:.4f}")
    print(f"    Text: {content[:130]}...\n")

cur.close()
conn.close()
wsl_process.terminate()
print("🏆 PostgreSQL + pgvector setup is 100% complete and verified!")