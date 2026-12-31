# TrustMed

Offline question answering over 40 English medication leaflets, built on retrieval-augmented generation (RAG). Before an answer reaches the user, it is split into atomic claims. Each claim is checked against the leaflet text with a natural language inference (NLI) cross-encoder, and only then is the answer shown.

Graduation project, Faculty of Artificial Intelligence, Al-Balqa Applied University, 2026/2027.

<p align="center">
  <img src="explanation/trustmed_chat_demo.gif" alt="TrustMed demo: several questions in one chat" width="760">
</p>

| Video | What it shows |
|---|---|
| [`trustmed_chat_demo.mp4`](explanation/trustmed_chat_demo.mp4) | One chat with several questions (2 min, no sound) |
| [`trustmed_results_video.mp4`](explanation/trustmed_results_video.mp4) | How the system works and all test results (3:20, English voice and captions) |

The results poster is in [`explanation/results_poster_final.png`](explanation/results_poster_final.png) (Arabic: [`results_poster_final_ar.png`](explanation/results_poster_final_ar.png)). The thesis is in [`docs/TrustMed_Thesis_Chapters_1_to_6.pdf`](docs/TrustMed_Thesis_Chapters_1_to_6.pdf).

## Results

All numbers come from test data that was used once, after every setting had been fixed on development data (Chapter 5).

| Measure | Result |
|---|---|
| Retrieval: a gold passage among the top 5 (Benchmark B, 32 answerable test questions) | question-level Recall@5 (Hit@5) 0.844, MRR@8 0.709; every gold passage in the top 5: 25 of 32 |
| Claim judgement (Benchmark A, 108 test pairs) | macro-F1 0.768, accuracy 76.9% |
| Contradicted claims (Benchmark A) | precision 1.00, recall 0.62 (18 of 29) |
| Failing claims released (Benchmark A) | 12 of 65 (18.5%) |
| Failing answers released (Benchmark B, 40 test questions) | 0 of 2 (2 of 2 without the guardrail) |
| Fully supported answers released (Benchmark B) | 18 of 26 (69%) |
| Failing answers detected (Benchmark C, 47 answers) | 17 of 22 claim by claim, 10 of 22 for the whole answer |
| Citations of the 24 released claims | the shown passage states the claim: 18 of 24 (75%, 95% CI 55–88%); right leaflet 24, right section 22 |
| Stress test: claims written without passages (107 claims) | 40 of 88 failing claims released (45.5%) |
| Time per answer on the laptop (CPU), measured end to end | median 55.2 s, 95th percentile 69.0 s (90% generation, 10% checking); first question 76.8 s |

The stress test is not the behaviour of the system. In TrustMed the generator reads the passages, and its 100 Benchmark B answers held only 5 failing claims in 186. The test shows that errors the generator makes by itself are much harder for the NLI model than the constructed errors of Benchmark A.

## Project structure

```
Trustmed/
├── data/
│   ├── medical/
│   │   ├── raw/                     # the 40 leaflet PDFs and manifest.csv (§3.3)
│   │   └── processed/               # output of ingestion.py: chunks (JSON) and the check report
│   └── benchmarks/
│       ├── benchmark_a/             # 263 claim-evidence pairs, labels, dev/test split, results
│       ├── benchmark_b/             # 100 questions, answers, claim labels, natural set, citations, results
│       ├── benchmark_c/             # 47 answers with more than one claim, results
│       ├── smoke_test_questions.csv # 10 fixed questions for the smoke test
│       └── retrieval_pilot_*.csv    # 20 pilot questions and their results
├── src/
│   ├── helpers/config.py            # paths, models, chunk size, k, temperature, thresholds
│   ├── build_corpus.py              # builds the 40-leaflet corpus (40 active substances, 32 classes)
│   ├── ingestion.py                 # reads PDFs, splits them into six sections, handles tables, chunks the text
│   ├── populate_postgres.py         # embeddings (all-MiniLM-L6-v2), PostgreSQL + pgvector, HNSW index
│   ├── inspect_postgres.py          # inspects what was stored in the database
│   ├── retrieval.py                 # fetches the top-k passages (k = 5)
│   ├── retrieval_check.py           # retrieval metrics: Hit@k, MRR
│   ├── generate.py                  # Llama 3.2 3B through Ollama (temperature 0, seed 42, constrained prompt)
│   ├── guardrail.py                 # claim splitting (spaCy), DeBERTa-v3 NLI scoring, per-claim status, release
│   ├── smoke_test.py                # quick check after every change (not an evaluation)
│   ├── benchmark_a/                 # building, labelling and scoring Benchmark A (evaluate/ holds the scoring)
│   ├── benchmark_b/                 # Benchmark B, claim labels, natural set, citation and error sheets
│   ├── benchmark_c/                 # building and scoring Benchmark C
│   └── ui/                          # web interface: app.py (server), medicine_check.py, leaflet_page.py, static/
├── docs/                            # thesis (Word and PDF), labelling guides, extraction checks (§3.4)
├── explanation/                     # posters, videos, figures and explainers for the team
├── notebooks/                       # experiment notebooks
├── requirements.txt
└── README.md
```

## Setup

1. Install the Python dependencies:
   ```
   conda activate trustmed_env
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```
2. Start Ollama and pull the local model:
   ```
   ollama pull llama3.2:3b
   ```
3. Run PostgreSQL with the pgvector extension. In this project it runs inside WSL. The database name, user and port are set in `src/helpers/config.py`. The password is not in the code: put it in a file named `.env` at the root of the project, with one line `TRUSTMED_DB_PASSWORD=...`. The `.env` file is never uploaded.
4. The leaflets are not in this repository. They belong to their publishers on the electronic Medicines Compendium (emc), so the 40 PDFs and the files that hold their full text (the extracted chunks) stay on the team's computers. `data/medical/raw/manifest.csv` gives, for each leaflet, its emc URL, revision date and SHA-256 checksum: `python src/build_corpus.py` downloads them again, and the checksums show whether a file is the exact version that was evaluated (emc may have published a newer one since). The benchmark files keep the short leaflet passages that were judged, because the labels refer to them. Commits before 31 December 2026 still contain the PDFs; the exact evaluated files can be given to the examiners on request.

## Running the system

Build the database once:

```
python src/build_corpus.py        # the 40 leaflets and the manifest
python src/ingestion.py           # extract the text: six sections, 1,060 chunks
python src/populate_postgres.py   # compute embeddings and store them in pgvector
python src/retrieval_check.py     # check retrieval quality
```

Start the interface:

```
python src/ui/app.py              # http://127.0.0.1:8600
```

Loading the models takes about a minute. The page works like a chat: each question and its answer appear one under the other, and every released sentence has a citation that opens the leaflet page with the passage highlighted. The interface must not be tried on Benchmark B questions.

After every code change, run the smoke test:

```
python src/smoke_test.py --fast            # retrieval only, a few seconds
python src/smoke_test.py                   # full run, about 5 minutes
python src/smoke_test.py --save-baseline   # when the change was intended
```

## How an answer is released

Each claim gets one of three statuses, from the NLI scores after temperature scaling (T = 3.58) and the maximum over the 5 passages:

| Status | Rule |
|---|---|
| Contradicted | contradiction ≥ τc = 0.70 |
| Supported | otherwise, entailment ≥ τe = 0.15 |
| Insufficiently supported | otherwise |

An answer is released only if every claim is Supported (Table 3.5). Otherwise it is withheld, and this is what every benchmark measures. The thresholds were chosen on the Benchmark A development split, to lower the false-accept rate while keeping the false-reject rate at or below 25% (§3.12).

The interface follows the same two actions:

| Decision | What the user sees |
|---|---|
| Released: every claim Supported | The answer with a citation for each sentence, under the badge "Checked against the leaflet". The details list each claim, the passage the checker matched, the two scores (model outputs, not probabilities), the rule, and the time of each stage. |
| Withheld: any claim not Supported | The abstention message, one line with the reason (disagrees with the leaflet, part could not be checked, or not found in the leaflet), up to three passages of the leaflet in its own words with the shared words marked, and a tip with two example questions. Nothing of the draft: the server sends no sentence, claim or score of a withheld answer to the page. |

The withheld draft can be seen only in developer mode (`python src/ui/app.py --dev`, with a banner on the page), for the examination and for error analysis. `python src/ui/replay_display.py` replays the 40 frozen test answers of Benchmark B through the real page: no failing claim appeared in a released answer and no sentence of a withheld draft appeared on the page.

Greetings are answered without a search. Questions in Arabic or another language get a fixed reply that the system reads English only, because the NLI model cannot judge other languages. A question that names a medicine without a leaflet is not searched. Questions that mention a warning sign, such as chest pain, show an emergency notice first (call 911 in Jordan), and questions about the user's own situation, such as a pregnancy, show a notice that the check is against the leaflet and not against the user's situation. If a model or the database cannot be loaded, the server refuses every question.

## Benchmarks

| | What it holds | Size | Labelled by |
|---|---|---|---|
| A | claim and passage: S / C / I | 263 pairs (155 dev, 108 test) | two students per pair and a second round, kappa 0.865 |
| B | questions for the whole system | 100 questions (60 dev, 40 test) | two students per claim, kappa 0.73 |
| C | answers with more than one claim | 47 answers | two students, the third decides |
| Natural set | claims written without passages (stress test) | 107 claims from the 40 test questions | two students, the third decides, kappa 0.72 |
| Citations | is the shown source right? | the 24 released claims | two students, the third decides |

No AI tool was used for labelling. Test files are used once: the scripts refuse a second run unless `--rerun-reason "..."` is given, and the reason is logged.

### Benchmark A (§3.5.1, RQ1 and RQ3)

The labelling guideline is in [docs/annotation/benchmark_a_guideline.md](docs/annotation/benchmark_a_guideline.md).

```
python src/benchmark_a/select_evidence.py              # 1. drafting_sheet.csv: a claim for each chunk
python src/benchmark_a/build_candidates.py             # 2. candidates.csv: choose following Table 3.3
python src/benchmark_a/make_sheets.py                  # 3. blind labelling sheets, two students per pair
python src/benchmark_a/agreement.py                    # 4. kappa, discussion, adjudication, benchmark_a_final.csv
python src/benchmark_a/split.py                        # 5. dev/test split by leaflet, plus 5 folds
python src/benchmark_a/natural_errors.py sheets|back   # natural errors from the Benchmark B answers

python src/benchmark_a/evaluate/score_pairs.py --model base   # NLI scores for each pair
python src/benchmark_a/evaluate/select_on_dev.py              # dev only: checkpoint, T, τe and τc, 5-fold CV
python src/benchmark_a/evaluate/final_test.py                 # test split, run once
```

### Benchmark B (§3.5.2, RQ2, RQ5 and RQ6)

```
python src/benchmark_b/build_benchmark_b.py
python src/benchmark_b/make_review_sheet.py [--back]
python src/benchmark_b/run_benchmark_b.py decide            # dev only: index, embedding, k
python src/benchmark_b/run_benchmark_b.py generate          # answers to the 100 questions without the guardrail
python src/benchmark_b/claim_sheets.py [--back]             # claim labels
python src/benchmark_b/guard_benchmark_b.py score|test
python src/benchmark_b/natural_set.py generate|sheets|back|decide|final|score   # stress test
python src/benchmark_b/citation_sheets.py [--back|--final]  # citation correctness (Table 5.17)
python src/benchmark_b/error_sheet.py [--back]              # error analysis
```

### Benchmark C (§3.5.3, RQ4)

```
python src/benchmark_c/build_benchmark_c.py facts|pool|decide|build
python src/benchmark_c/score_benchmark_c.py                 # run once
```

## Audit evidence (31 December 2026)

The supervisor's follow-up audit asked for evidence that the tables can be rebuilt and that the interface shows what Chapter Five measured. The answer to each audit item, with its evidence file, is in [`docs/TrustMed_audit_response_2026-12-31.pdf`](docs/TrustMed_audit_response_2026-12-31.pdf). Each script reads saved files only, except where a model run is named, and writes to `data/audit/` or next to the results.

| Script | What it checks | Output |
|---|---|---|
| `src/ui/replay_display.py` | what a user sees for the 40 frozen test answers (normal mode) | `data/benchmarks/benchmark_b/results/replay/` |
| `src/audit/ui_checks.py` | logged interface checks: invalid input, languages, unknown medicines, warning signs, history, service failure, network | `data/audit/ui_checks.md` |
| `src/timing_end_to_end.py --keep-awake` | time of every stage and total, and the memory of all pipeline processes (model run) | `data/benchmarks/end_to_end_timing.json` |
| `src/audit/reproduce_tables.py` | Tables 5.11 to 5.21 recomputed from the saved rows | `data/audit/reproduce_tables.csv` |
| `src/audit/release_manifest.py` | commit, versions, model digests and checksums of the leaflets and frozen files | `data/audit/release_manifest.json` |
| `src/audit/provenance.py` | row-level source of every Benchmark A pair and Benchmark C claim | `data/audit/a_pair_manifest.csv`, `c_lineage.csv` |
| `src/audit/agreement_tables.py` | contingency tables and kappa by pair of students | `data/audit/agreement/` |
| `src/audit/retrieval_coverage.py` | Hit@k, all gold passages in the top 5, and retrieval along the path of the interface | `data/audit/retrieval_coverage.json` |
| `src/audit/text_bounds.py` | NLI input lengths with the DeBERTa tokenizer, chunk overlaps, and the omitted boxes | `data/audit/text_bounds.json` |
| `src/audit/chronology.py` | when each setting was chosen, against when each test was run | `data/audit/selection_chronology.csv` |

## Notes

- Before NLI, each claim is cleaned (`ClaimDecomposer`): "According to Passage 2" is removed, and an instruction is turned into a statement ("Store below 30°C" becomes "You should store it below 30°C"), because NLI gives an instruction an entailment of almost 0. The original sentence is the one shown, and the leaflet text is never changed.
- The guardrail checks whether an answer is supported by the leaflet (faithfulness). It does not check clinical correctness, and there has been no clinical review of the system.
- The system is a research prototype. It does not diagnose disease, prescribe treatment, or replace a pharmacist or doctor.
