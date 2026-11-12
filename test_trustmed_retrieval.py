"""Read-only TrustMed retrieval diagnostic. Run from WSL with trustmed conda env."""
import getpass
import os
import psycopg2
from sentence_transformers import SentenceTransformer

TESTS = [
    ('Cetirizine', 'How common are tics as a side effect of cetirizine?', ['very rare', 'tics']),
    ('Warfarin', 'What warnings and precautions should I know before taking warfarin?', ['warning', 'precaution']),
]

password = os.environ.get('PGPASSWORD') or getpass.getpass('PostgreSQL password: ')
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
conn = psycopg2.connect(host='localhost', port=5432, dbname='trustmed_db', user='postgres', password=password)
try:
    with conn.cursor() as cur:
        for med, question, terms in TESTS:
            vec = model.encode(question, normalize_embeddings=True)
            vector_literal = '[' + ','.join(str(float(x)) for x in vec) + ']'
            cur.execute('''
                SELECT id, medicine, section, page, content,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM leaflet_chunks
                WHERE LOWER(medicine) LIKE %s AND embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector
                LIMIT 3
            ''', (vector_literal, f'%{med.lower()}%', vector_literal))
            rows = cur.fetchall()
            print('\n' + '=' * 78)
            print('QUESTION:', question)
            print('TOP-3 COUNT:', len(rows))
            for rank, (id_, medicine, section, page, content, sim) in enumerate(rows, 1):
                print(f'\n#{rank} ID={id_} {medicine} {section} page={page} similarity={float(sim):.4f}')
                print('KEYWORD FLAGS:', {term: term in content.lower() for term in terms})
                print('CONTENT:', content[:1100])
finally:
    conn.close()
