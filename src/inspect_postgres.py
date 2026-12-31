import os
import re
import csv
import subprocess
import time
import psycopg2
from pgvector.psycopg2 import register_vector

from helpers.config import settings

# ==========================================
# PostgreSQL connection settings
# ==========================================
DB_PORT = "5432"
DB_NAME = "trustmed_db"
DB_USER = "postgres"
DB_PASS = settings.DB_PASSWORD   # from .env (never in the code)


def ensure_postgres_and_connect():
    """Makes sure the PostgreSQL server is running inside WSL, then connects."""
    for host_candidate in ["127.0.0.1", "localhost"]:
        try:
            conn = psycopg2.connect(
                host=host_candidate,
                port=DB_PORT,
                dbname=DB_NAME,
                user=DB_USER,
                password=DB_PASS,
                connect_timeout=3
            )
            print(f"✅ Connected directly to PostgreSQL via {host_candidate}")
            return conn, None
        except Exception:
            pass

    print("🔧 PostgreSQL is not responding locally. Starting service in WSL...")
    wsl_cmd = "service postgresql start && sleep 600"
    wsl_process = subprocess.Popen(["wsl", "-u", "root", "bash", "-c", wsl_cmd])
    time.sleep(3)

    wsl_ip = subprocess.check_output(["wsl", "hostname", "-I"]).decode("utf-8").strip().split()[0]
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
            print(f"✅ Connected to PostgreSQL via {host_candidate}")
            return conn, wsl_process
        except Exception as e:
            print(f"   (Tried {host_candidate}: {e})")

    if wsl_process:
        wsl_process.terminate()
    raise RuntimeError("❌ Could not connect to PostgreSQL. Make sure populate_postgres.py ran first.")


def inspect_database_and_chunks():
    conn, wsl_process = ensure_postgres_and_connect()
    register_vector(conn)
    cur = conn.cursor()

    print("\n" + "=" * 65)
    print("📊 1. OVERVIEW OF POSTGRESQL TABLES & INDEXES")
    print("=" * 65)

    # Show the tables in the database
    cur.execute("""
        SELECT table_name 
        FROM information_schema.tables 
        WHERE table_schema = 'public';
    """)
    tables = [r[0] for r in cur.fetchall()]
    print(f"• Tables in '{DB_NAME}': {tables}")

    # Show the indexes, to confirm that HNSW exists
    cur.execute("""
        SELECT indexname, indexdef 
        FROM pg_indexes 
        WHERE tablename = 'leaflet_chunks';
    """)
    indexes = cur.fetchall()
    print("• Configured Indexes on 'leaflet_chunks':")
    for idx_name, idx_def in indexes:
        print(f"  - {idx_name}: {idx_def}")

    # Total number of chunks and medicines
    cur.execute("""
        SELECT COUNT(*), COUNT(DISTINCT medicine), MIN(token_count), MAX(token_count), ROUND(AVG(token_count), 1)
        FROM leaflet_chunks;
    """)
    total_chunks, total_meds, min_tok, max_tok, avg_tok = cur.fetchone()
    print(f"\n• Total Chunks Stored : {total_chunks}")
    print(f"• Distinct Medicines  : {total_meds} (Target in Proposal: 20)")
    print(f"• Token Count Stats   : Min = {min_tok} | Avg = {avg_tok} | Max = {max_tok} (Limit: 256)")

    print("\n" + "=" * 65)
    print("📑 2. DISTRIBUTION BY SECTION")
    print("=" * 65)
    cur.execute("""
        SELECT section, COUNT(*) AS chunk_count, ROUND(AVG(token_count), 1) AS avg_tokens
        FROM leaflet_chunks
        GROUP BY section
        ORDER BY section;
    """)
    sec_rows = cur.fetchall()
    print(f"{'Section Name':<25} | {'Chunks Count':<15} | {'Avg Tokens':<12}")
    print("-" * 58)
    for sec, cnt, avg_t in sec_rows:
        print(f"{str(sec):<25} | {cnt:<15} | {avg_t:<12}")

    print("\n" + "=" * 65)
    print("💊 3. DISTRIBUTION BY MEDICINE & SECTION COVERAGE")
    print("=" * 65)
    cur.execute("""
        SELECT medicine, COUNT(*) AS chunks, COUNT(DISTINCT section) AS distinct_sections
        FROM leaflet_chunks
        GROUP BY medicine
        ORDER BY medicine;
    """)
    med_rows = cur.fetchall()
    print(f"{'Medicine':<30} | {'Total Chunks':<14} | {'Detected Sections (out of 6)'}")
    print("-" * 75)
    low_section_meds = []
    for med, cnt, sec_cnt in med_rows:
        flag = "⚠️ (Check section splitting!)" if sec_cnt < 4 else "✅"
        if sec_cnt < 4:
            low_section_meds.append(med)
        print(f"{med:<30} | {cnt:<14} | {sec_cnt} sections {flag}")

    print("\n" + "=" * 65)
    print("🔍 4. AUTOMATED CHUNKING QUALITY DIAGNOSTICS")
    print("=" * 65)

    cur.execute("SELECT id, medicine, section, page, token_count, content FROM leaflet_chunks ORDER BY id;")
    all_rows = cur.fetchall()

    subword_artifacts = []      # chunks that start with or contain ## because of tokenizer.decode
    coord_artifacts = []        # chunks that contain PyMuPDF coordinates by mistake
    over_limit_chunks = []      # chunks longer than 256 tokens
    tiny_chunks = []            # very short chunks (under 25 tokens)
    mid_word_starts = []        # chunks that start in the middle of a word

    for row_id, med, sec, pg, tok_cnt, content in all_rows:
        text = content.strip()
        if "##" in text:
            subword_artifacts.append((row_id, med, sec, text[:80]))
        if re.search(r"\(\s*\d+\.\d+\s*,\s*\d+\.\d+", text):
            coord_artifacts.append((row_id, med, sec, text[:80]))
        if tok_cnt and tok_cnt > 256:
            over_limit_chunks.append((row_id, med, tok_cnt))
        if tok_cnt and tok_cnt < 25:
            tiny_chunks.append((row_id, med, sec, tok_cnt, text))
        if text and text[0].islower() and not text.startswith(("e.g.", "i.e.")):
            mid_word_starts.append((row_id, med, sec, text[:60]))

    print(f"1. Token Limit Exceeded (>256 tokens) : {len(over_limit_chunks)} chunks "
          f"{'✅ PASS' if not over_limit_chunks else '❌ FAIL'}")
    print(f"2. Coordinate Tuple Leaks in Text     : {len(coord_artifacts)} chunks "
          f"{'✅ PASS' if not coord_artifacts else '❌ FAIL'}")
    print(f"3. WordPiece '##' Subword Artifacts   : {len(subword_artifacts)} chunks "
          f"{'✅ PASS' if not subword_artifacts else '⚠️ WARNING (from tokenizer.decode)'}")
    print(f"4. Very Short Tail Chunks (<25 tokens): {len(tiny_chunks)} chunks")
    print(f"5. Low Section Granularity Medicines  : {len(low_section_meds)} medicines "
          f"{'✅ PASS' if not low_section_meds else '⚠️ WARNING (page-level section regex)'}")

    if subword_artifacts:
        print("\n   📌 Sample WordPiece '##' artifact detected:")
        sample_id, sample_med, sample_sec, sample_txt = subword_artifacts[0]
        print(f"      [ID {sample_id} | {sample_med} | {sample_sec}]: \"{sample_txt}...\"")

    print("\n" + "=" * 65)
    print("📖 5. SAMPLE CHUNKS FROM POSTGRESQL")
    print("=" * 65)
    for row_id, med, sec, pg, tok_cnt, content in all_rows[:5]:
        print(f"[Chunk #{row_id}] Medicine: {med} | {sec} | Page: {pg} | Tokens: {tok_cnt}")
        print(f"Content: {content[:220]}...")
        print("-" * 65)

    # Export every chunk to a CSV file that opens easily in Excel or VS Code
    csv_out = "postgres_chunks_inspection.csv"
    with open(csv_out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "medicine", "section", "page", "token_count", "content"])
        for row in all_rows:
            writer.writerow(row)
    print(f"\n💾 Exported all {len(all_rows)} chunks to '{csv_out}' so you can browse them easily in Excel or VS Code!")

    cur.close()
    conn.close()
    if wsl_process:
        wsl_process.terminate()


if __name__ == "__main__":
    inspect_database_and_chunks()