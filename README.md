# TrustMed

نظام أسئلة وأجوبة عن نشرات الأدوية، بيشتغل offline (RAG)، وفيه NLI guardrail بيفحص كل claim بالجواب قبل ما يوصل للمستخدم.

```
trustmed/
│
├── data/
│   ├── medical/
│   │   ├── raw/                            # الـ 40 نشرة (PDF) + manifest.csv + excluded_leaflets.csv (§3.3)
│   │   ├── raw_archive_before_corpus_fix/  # النشرات القديمة المكررة (مؤرشفة، مش محذوفة)
│   │   └── processed/                      # ناتج ingestion.py: الـ chunks (JSON) + تقرير الفحص
│   └── benchmarks/                         # هلأ: retrieval_pilot_questions.csv (20 سؤال تجريبي)
│                                           # GP2 (§3.5): Benchmark A = 300 claim–evidence pairs،
│                                           #   Benchmark B = 100 سؤال (80 إلهم جواب + 20 بدون)،
│                                           #   Benchmark C = 50 جواب فيه أكتر من claim
│
├── src/
│   ├── helpers/
│   │   └── config.py           # الإعدادات: المسارات، أسماء الموديلات، الـ chunk (200 توكن، تداخل 40)
│   │
│   │   # Stage A: تجهيز النشرات (§3.3–3.6)
│   ├── build_corpus.py         # بيبني مجموعة الـ 40 نشرة (40 مادة فعالة، 32 فئة، 1060 chunk) وبيكتب الـ manifest
│   ├── ingestion.py            # قراءة الـ PDF بالترتيب، الأقسام الستة، الجداول، والتقطيع لـ chunks
│   ├── populate_postgres.py    # embeddings (all-MiniLM-L6-v2) + PostgreSQL/pgvector + فهرس HNSW
│   ├── inspect_postgres.py     # فحص اللي انحفظ بالداتابيس
│   │
│   │   # Stage B: البحث والتوليد (§3.7–3.8)
│   ├── retrieval.py            # بيجيب أقرب k مقاطع (هلأ k = 3، والنهائي بينختار من {1, 3, 5, 8} حسب §3.8)
│   ├── retrieval_check.py      # فحص البحث: Hit@1، Hit@3، MRR
│   ├── generate.py             # Llama 3.2 3B محلياً عبر Ollama (temperature 0، seed 42، البرومبت المقيد)
│   │
│   │   # Stage C: التحقق (§3.9–3.10)
│   ├── guardrail.py            # تقطيع الجواب لـ claims (spaCy) + فحص DeBERTa-v3 NLI + قاعدة القرار بعتبتين τe و τc
│   │
│   └── smoke_test.py           # 10 أسئلة ثابتة بعد كل تعديل: شو تغيّر عن الـ baseline؟
│
├── docs/
│   └── validation/             # فحص الاستخراج (§3.4): جدول النشرات، سجل الأخطاء، صور قبل/بعد
│
├── explanation/                # للفريق بس، مش جزء من النظام: دليل لفهم كل سكربت + أداة بتشرح الـ ingestion خطوة خطوة
│
├── evaluation/                 # (GP2) سكريبتات نتائج الفصل الخامس
├── app.py                      # (GP2) الواجهة (Streamlit)
├── TrustMed_Prototype.ipynb    # دفتر التجارب
├── requirements.txt
└── README.md
```

## التشغيل
```
python src/build_corpus.py
python src/ingestion.py
python src/populate_postgres.py
python src/retrieval_check.py
```

## فحص سريع بعد كل تعديل (smoke test)
10 أسئلة ثابتة (`data/benchmarks/smoke_test_questions.csv`): 7 إلهم جواب و3 ما إلهم.
السكريبت بيقارن النتيجة بآخر baseline معتمد (`data/benchmarks/smoke_test_baseline.json`)، وبيحكي شو تغيّر:
الـ chunks المسترجعة، نص الجواب، أو قرار الـ guardrail.
```
python src/smoke_test.py --fast            # retrieval بس، ثواني
python src/smoke_test.py                   # الـ pipeline كامل، حوالي 5 دقايق على CPU
python src/smoke_test.py --save-baseline   # إذا التغيير مقصود (صلّحنا شي)، بنعتمده
```
هاد مش تقييم: ما بنطلع منه أرقام للتقرير، بس بيكشف إذا تعديل كسر شي.

## بناء Benchmark A (§3.5.1، 300 زوج claim–evidence)
الدليل الكامل وطريقة التصنيف: [docs/annotation/benchmark_a_guideline.md](docs/annotation/benchmark_a_guideline.md).
كل الملفات بتنحفظ بـ `data/benchmarks/benchmark_a/`، وبين كل خطوة في شغل يدوي إلنا:
```
python src/benchmark_a/select_evidence.py    # 1. drafting_sheet.csv: نكتب claim لكل مقطع
python src/benchmark_a/build_candidates.py   # 2. candidates.csv: نراجع ونختار keep=y حسب Table 3.3
python src/benchmark_a/make_sheets.py        # 3. أوراق تصنيف عمياء: كل item بيصنّفه تنتين
python src/benchmark_a/agreement.py          # 4. kappa ≥ 0.70، نقاش، حَكَم، benchmark_a_final.csv
python src/benchmark_a/split.py              # 5. dev/test 60:40 حسب النشرة + 5 folds
```

## تقييم Benchmark A (RQ1 + RQ3، §3.12–3.13)
بعد ما يطلع `benchmark_a_split.csv`. النتائج بتنحفظ بـ `evaluation/results/benchmark_a/`:
```
python evaluation/benchmark_a/score_pairs.py --model base    # درجات الـ NLI لكل زوج (وكمان --model small للمقارنة)
python evaluation/benchmark_a/select_on_dev.py               # على الـ dev بس: checkpoint، temperature، τe و τc، 5-fold CV
python evaluation/benchmark_a/final_test.py                  # الـ test مرة وحدة: النتائج النهائية + الرسومات
```
`final_test.py` بيرفض ينشغّل مرة تانية إلا مع `--rerun-reason` (وبيسجّل السبب).

## ملاحظات
- الداتابيس مش مجلد بالمشروع: PostgreSQL + pgvector شغّالة جوا WSL.
- العتبات τe و τc مش أرقام ثابتة: بتنختار على الـ development split من Benchmark A (60:40). النقطة النهائية هي اللي بتقلّل الـ false acceptance، بشرط إنه الـ false rejection ما يزيد عن 25% (§3.12).
- ملفات الـ PDF مش بالـ repo: build_corpus.py بينزّلها من emc، والروابط و SHA-256 موجودين بـ manifest.csv.
- قبل الـ NLI، كل claim بيتنظّف (`ClaimDecomposer` بـ guardrail.py):
  - بتنشال بادئات زي "According to Passage 2" و "However".
  - عنوان القائمة اللي بينتهي بـ ":" ما بينحسب claim.
  - جملة الأمر بتصير خبرية: "Store below 30°C" ← "You should store it below 30°C".

  السبب: موديل الـ NLI بيعطي جملة الأمر entailment ≈ 0 حتى لو منسوخة حرفياً من النشرة.
  الـ claim الأصلي هو اللي بينعرض، ونص النشرة (premise) ما بيتغيّر.
  نفس التنظيف بينطبق على Benchmark A (`score_pairs.py`) وعلى الـ whole-answer baseline، عشان المقارنة تكون عادلة.
- السكريبتات بتشتغل بـ conda env اسمه `trustmed_env` (`conda activate trustmed_env`). الـ python العادي ما فيه psycopg2.
