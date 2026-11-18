"""Offline, read-only corpus comparison; no database access. Pilot phrase matching only."""
import argparse, csv, json, re, hashlib
from pathlib import Path
from datetime import datetime
from collections import Counter

TITLES = {'Section 1':'Uses and Indications','Section 2':'Warnings, Precautions and Contraindications','Section 3':'Dosage and Administration','Section 4':'Side Effects','Section 5':'Storage Instructions','Section 6':'Ingredients and Package Contents','Instructions for use':'Instructions for Use','Front page':'Patient Information Leaflet'}
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
def enriched(c):
    return f"{c['medicine']} - {TITLES[c['section']]}\n{c['content']}"
def norm(s):
    return re.sub(r'\s+', '', s.casefold().replace('’', "'").replace('‘', "'"))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',type=Path,default=Path('data/medical/processed/trustmed_leaflets_chunks_31.json'))
    p.add_argument('--questions',type=Path)
    p.add_argument('--output',type=Path,default=Path('data/benchmarks/title_enrichment'))
    a=p.parse_args()
    chunks=json.loads(a.corpus.read_text(encoding='utf-8-sig'))
    if len(chunks)!=837 or len({c['filename'] for c in chunks})!=31: raise ValueError('Expected 837 chunks and 31 PDFs; verify snapshot')
    if any(not c['content'].strip() or not c['medicine'].strip() for c in chunks): raise ValueError('Empty content or medicine')
    texts={'A_original':[c['content'] for c in chunks], 'B_title':[enriched(c) for c in chunks]}
    print('Chunks:',len(chunks),'PDFs:',len({c['filename'] for c in chunks}))
    print('Sections:',dict(Counter(c['section'] for c in chunks)))
    example=next(c for c in chunks if c['medicine'].casefold()=='ramipril' and c['section']=='Section 4')
    print('\nBEFORE:\n',example['content'],'\n\nAFTER:\n',enriched(example))
    from sentence_transformers import SentenceTransformer
    import numpy as np
    model=SentenceTransformer(MODEL,device='cpu',local_files_only=True)
    limit=model.max_seq_length
    token_stats={}
    for label,items in texts.items():
        lengths=[len(model.tokenizer(t,add_special_tokens=True,truncation=False)['input_ids']) for t in items]
        token_stats[label]={'max_tokens':max(lengths),'over_limit':sum(n>min(limit,256) for n in lengths)}
        print(label,token_stats[label])
        if token_stats[label]['over_limit']: raise ValueError('Token limit exceeded; comparison stopped without truncation')
    if not a.questions:
        print('Preparation checks passed. No retrieval evaluation requested.');return
    with a.questions.open(encoding='utf-8-sig',newline='') as f: qs=list(csv.DictReader(f))
    required={'qid','medicine','question','gold_section','gold_phrases'}
    if not qs or any(None in q or not required.issubset(q) or any(not (q[k] or '').strip() for k in required) for q in qs): raise ValueError('Invalid pilot CSV; expected populated qid,medicine,question,gold_section,gold_phrases with properly quoted fields')
    if len({q['qid'] for q in qs})!=len(qs): raise ValueError('Duplicate question IDs')
    gold=[]; filtered=[]
    for q in qs:
        candidates=[i for i,c in enumerate(chunks) if c['medicine'].casefold()==q['medicine'].casefold()]
        phrases=[norm(s) for s in q['gold_phrases'].split('|') if s.strip()]
        hits={i for i in candidates if chunks[i]['section']==q['gold_section'] and any(s in norm(chunks[i]['content']) for s in phrases)}
        if not candidates or not hits: raise ValueError(f"No matching gold for {q['qid']}; inspect reference before evaluation")
        filtered.append(candidates);gold.append(hits)
    def encode(items): return model.encode(items,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=True)
    queries=encode([q['question'] for q in qs]); rows=[]; metrics=[]; evidence=[]
    for label,items in texts.items():
        vectors=encode(items)
        for mode in ['filtered','unfiltered']:
            group=[]
            for j,(q,v) in enumerate(zip(qs,queries)):
                scores=vectors@v
                candidates=filtered[j] if mode=='filtered' else range(len(chunks))
                top=sorted(candidates,key=lambda i:(-float(scores[i]),i))[:8]
                rank=next((r for r,i in enumerate(top,1) if i in gold[j]),0)
                row=dict(variant=label,mode=mode,qid=q['qid'],rank=rank);rows.append(row);group.append(row)
                evidence.append(dict(row,question=q['question'],results=[dict(rank=r,similarity=float(scores[i]),gold_phrase_match=i in gold[j],chunk=chunks[i]) for r,i in enumerate(top,1)]))
            for k in [1,3,5,8]:
                metrics.append(dict(variant=label,mode=mode,k=k,n=len(group),hit=sum(0<r['rank']<=k for r in group)/len(group),mrr=sum(1/r['rank'] if 0<r['rank']<=k else 0 for r in group)/len(group)))
    out=a.output/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True,exist_ok=False)
    for name,items in [('metrics',metrics),('questions',rows)]:
        with (out/f'{name}.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    (out/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(dict(model=MODEL,corpus_sha256=hashlib.sha256(a.corpus.read_bytes()).hexdigest(),chunks=len(chunks),pdfs=31,token_stats=token_stats,questions=len(qs),question_medicines=len({q['medicine'].casefold() for q in qs}),metrics=metrics),indent=2),encoding='utf-8')
    for m in metrics: print(m)
    print('Saved:',out)
if __name__=='__main__': main()
