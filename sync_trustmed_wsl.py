"""Synchronize TrustMed JSON chunks into local PostgreSQL on WSL.
Requires a verified pg_dump backup before execution.
"""
import json
import os
import getpass
from pathlib import Path
from collections import Counter
import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
JSON_PATH = ROOT / 'data/medical/processed/trustmed_leaflets_chunks.json'
BACKUP_PATH = ROOT / 'backups/trustmed_before_sync_pg16.dump'

if not JSON_PATH.is_file():
    raise SystemExit(f'ERROR: JSON not found: {JSON_PATH}')
if not BACKUP_PATH.is_file() or BACKUP_PATH.stat().st_size < 1024:
    raise SystemExit(f'ERROR: First create and verify the backup: {BACKUP_PATH}')
chunks = json.loads(JSON_PATH.read_text(encoding='utf-8'))
if not isinstance(chunks, list) or not chunks:
    raise SystemExit('ERROR: Expected a nonempty JSON list.')
required = ('medicine', 'filename', 'section', 'page', 'token_count', 'content')
for i, item in enumerate(chunks):
    if any(k not in item for k in required) or not item['content'].strip():
        raise SystemExit(f'ERROR: Missing required fields/content at index {i}')
files = len({x['filename'] for x in chunks})
print(f'JSON: {len(chunks)} chunks, {files} unique filenames')
if len(chunks) != 837 or files != 31:
    raise SystemExit('STOP: Dataset does not match expected 837 chunks / 31 filenames. No changes made.')
print('Loading sentence-transformers/all-MiniLM-L6-v2 ...')
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
vectors = model.encode([x['content'] for x in chunks], batch_size=32, show_progress_bar=True, normalize_embeddings=False)
if len(vectors) != len(chunks) or vectors.shape[1] != 384:
    raise SystemExit('ERROR: Embedding shape mismatch.')
password = os.environ.get('PGPASSWORD') or getpass.getpass('PostgreSQL password: ')
conn = psycopg2.connect(host='127.0.0.1', port=5432, dbname='trustmed_db', user='postgres', password=password)
register_vector(conn)
try:
    with conn.cursor() as cur:
        cur.execute('SELECT COUNT(*), COUNT(DISTINCT filename) FROM leaflet_chunks')
        old = cur.fetchone()
        print(f'Current DB: {old[0]} chunks, {old[1]} filenames')
        print('Backup file:', BACKUP_PATH)
        confirmation = input('Type SYNC 837 to replace leaflet_chunks records: ').strip()
        if confirmation != 'SYNC 837':
            raise SystemExit('Cancelled. No database changes made.')
        # Keep schema changes and data replacement in a single transaction.
        cur.execute('ALTER TABLE leaflet_chunks ADD COLUMN IF NOT EXISTS page_end INTEGER')
        cur.execute('ALTER TABLE leaflet_chunks ADD COLUMN IF NOT EXISTS pl_number VARCHAR(255)')
        cur.execute('ALTER TABLE leaflet_chunks ADD COLUMN IF NOT EXISTS active_substance TEXT')
        cur.execute('ALTER TABLE leaflet_chunks ADD COLUMN IF NOT EXISTS revision_date TEXT')
        cur.execute('TRUNCATE TABLE leaflet_chunks RESTART IDENTITY')
        sql = '''INSERT INTO leaflet_chunks
            (medicine,filename,section,page,page_end,revision_date,pl_number,active_substance,token_count,content,embedding)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)'''
        for item, vec in zip(chunks, vectors):
            cur.execute(sql, (
                item['medicine'], item['filename'], item['section'], item['page'],
                item.get('page_end', item['page']), item.get('revision_date'),
                item.get('pl_number'), item.get('active_substance'),
                item['token_count'], item['content'], vec,
            ))
        cur.execute('SELECT COUNT(*), COUNT(DISTINCT filename) FROM leaflet_chunks')
        total, unique = cur.fetchone()
        if (total, unique) != (837, 31):
            raise RuntimeError(f'Post-insert validation failed: {(total, unique)}')
        cur.execute("SELECT section,COUNT(*) FROM leaflet_chunks WHERE LOWER(filename) LIKE '%warfarin%' GROUP BY section ORDER BY section")
        warfarin = cur.fetchall()
        print('Warfarin sections:', warfarin)
    conn.commit()
    print('SUCCESS: PostgreSQL now contains 837 chunks from 31 filenames.')
except BaseException:
    conn.rollback()
    print('Rolled back / no partial replacement committed.')
    raise
finally:
    conn.close()
