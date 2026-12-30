<div align="center">

# ✅ TrustMed

**نظام أسئلة وأجوبة عن نشرات الأدوية، بيشتغل offline، وبيفحص كل جملة بالجواب مقابل النشرة قبل ما توصل للمستخدم**

`Offline RAG` · `Llama 3.2 3B` · `pgvector` · `DeBERTa-v3 NLI guardrail` · `40 leaflets` · `CPU only`

<img src="src/ui/static/results_poster.png" alt="TrustMed trust scorecard" width="560">

مشروع تخرج · جامعة البلقاء التطبيقية · كلية الذكاء الاصطناعي · 2026/2027

</div>

---

## 🎯 النتائج باختصار

كلها على **بيانات test** انستخدمت **مرة وحدة**، بعد ما كل الإعدادات انقفلت (Chapter 5).

| شو قسنا | النتيجة |
|---|---|
| الأجوبة الغلط اللي انوقفت (Benchmark B، 40 سؤال) | **2 من 2** (بدون الحارس طلعوا الثنتين) |
| الحكم على الجمل (Benchmark A، 108 جملة) | **macro-F1 0.77**، accuracy 77% |
| الأغلاط المخبّاية بجواب طويل (Benchmark C) | **17 من 22** جملة جملة، مقابل **10** للجواب كله |
| المقطع الصح ضمن أول 5 (Recall@5) | **84%** |
| الأجوبة الصح اللي طلعت | **18 من 26** (الحارس بيسكت إذا مش متأكد) |
| الوقت للجواب على اللابتوب | حوالي **52 ثانية** (48 كتابة + 4 فحص) |

---

## ⚙️ كيف بيشتغل

```
السؤال ──► 1. البحث ──► 2. كتابة مسودة ──► 3. تقسيم لجمل + فحص NLI ──► 4. يطلع الجواب أو يسكت
           pgvector        Llama 3.2 3B        DeBERTa-v3 لكل جملة          كل الجمل S؟
           k = 5           temp 0, seed 42     T = 3.58                     آه ← الجواب + المصادر
                                               τe = 0.15, τc = 0.70         لأ ← "راجع الصيدلاني"
```

| الحالة | الشرط |
|---|---|
| 🔴 Contradicted | contradiction ≥ 0.70 |
| 🟢 Supported | entailment ≥ 0.15 |
| 🟡 Insufficient | غير هيك |

الجواب بيطلع **بس إذا كل جملة فيه Supported**. الأرقام بـ `src/helpers/config.py`.

---

## 🚀 التشغيل

```
conda activate trustmed_env        # الـ python العادي ما فيه psycopg2
python src/ui/app.py               # الواجهة: http://127.0.0.1:8600
```

بدها **Ollama** شغّال و**PostgreSQL** بالـ WSL. أول مرة بتاخد حوالي دقيقة لتحمّل الموديلات.
الواجهة زي الـ chat: كل سؤال وجوابه تحت بعض، وكل جواب فيه المصدر وصفحة النشرة ملوّنة.
⚠️ ما بنجرّب عليها أسئلة Benchmark B.

<details>
<summary><b>بناء قاعدة البيانات من الأول</b></summary>

```
python src/build_corpus.py         # الـ 40 نشرة: 40 مادة فعالة، 32 فئة
python src/ingestion.py            # قراءة الـ PDF، الأقسام الستة، 1,060 chunk
python src/populate_postgres.py    # embeddings + pgvector + HNSW
python src/retrieval_check.py      # فحص البحث
```
</details>

<details>
<summary><b>فحص سريع بعد كل تعديل (smoke test)</b></summary>

10 أسئلة ثابتة (7 إلهم جواب و3 لأ)، وبيحكي شو تغيّر عن الـ baseline. مش تقييم، وما بيطلع منه أرقام للتقرير.

```
python src/smoke_test.py --fast            # البحث بس، ثواني
python src/smoke_test.py                   # كامل، حوالي 5 دقايق
python src/smoke_test.py --save-baseline   # إذا التغيير مقصود
```
</details>

---

## 🧪 الـ Benchmarks

| | شو فيه | الحجم | مين صنّفه |
|---|---|---|---|
| **A** | جملة + مقطع: S / C / I | 263 زوج (155 dev، 108 test) | طالبتين لكل زوج + جولة تانية، kappa ≥ 0.70 |
| **B** | أسئلة للنظام كامل | 100 سؤال (60 dev، 40 test) | طالبتين لكل جملة، kappa 0.73 |
| **C** | أجوبة فيها أكتر من جملة | 47 جواب | طالبتين + التالتة بتقرر |

<details>
<summary><b>Benchmark A</b> (§3.5.1، RQ1 + RQ3)</summary>

```
python src/benchmark_a/select_evidence.py      # 1. نكتب claim لكل مقطع
python src/benchmark_a/build_candidates.py     # 2. نختار حسب Table 3.3
python src/benchmark_a/make_sheets.py          # 3. أوراق تصنيف عمياء
python src/benchmark_a/agreement.py            # 4. kappa، نقاش، حَكَم
python src/benchmark_a/split.py                # 5. dev / test + 5 folds
python src/benchmark_a/natural_errors.py sheets|back   # الأخطاء الطبيعية (A261 لـ A263)

python src/benchmark_a/evaluate/score_pairs.py --model base
python src/benchmark_a/evaluate/select_on_dev.py   # على الـ dev بس: T، τe، τc
python src/benchmark_a/evaluate/final_test.py      # الـ test مرة وحدة
```
</details>

<details>
<summary><b>Benchmark B</b> (§3.5.2، RQ2 + RQ5 + RQ6)</summary>

```
python src/benchmark_b/build_benchmark_b.py
python src/benchmark_b/make_review_sheet.py [--back]
python src/benchmark_b/run_benchmark_b.py decide      # على الـ dev: الفهرس، الـ embedding، k
python src/benchmark_b/run_benchmark_b.py generate    # أجوبة الـ 100 سؤال بدون حارس
python src/benchmark_b/claim_sheets.py                # تصنيف الجمل
python src/benchmark_b/guard_benchmark_b.py score|test
python src/benchmark_b/natural_set.py                 # مجموعة الأخطاء الطبيعية الإضافية
python src/benchmark_b/citation_sheets.py [--back|--final]   # هل المصدر صح؟ (Table 5.17)
python src/benchmark_b/error_sheet.py [--back]               # تحليل الأخطاء (Table 5.23)
```
</details>

<details>
<summary><b>Benchmark C</b> (§3.5.3، RQ4)</summary>

```
python src/benchmark_c/build_benchmark_c.py facts|pool|decide|build
python src/benchmark_c/score_benchmark_c.py           # مرة وحدة
```
</details>

🔒 **ملفات الـ test بتنستخدم مرة وحدة:** السكريبتات بترفض تنشغّل مرة تانية إلا مع `--rerun-reason`، وبتسجّل السبب.

---

## 📁 ترتيب المشروع

```
trustmed/
├── data/
│   ├── medical/raw/          # الـ 40 نشرة (PDF) + manifest.csv (روابط + SHA-256)
│   ├── medical/processed/    # الـ chunks + تقرير الفحص
│   └── benchmarks/           # A، B، C + النتائج
├── src/
│   ├── helpers/config.py     # كل الإعدادات (المسارات، الموديلات، k، العتبات)
│   ├── ingestion.py · populate_postgres.py · retrieval.py     # Stage A + B
│   ├── generate.py                                            # Llama 3.2 عبر Ollama
│   ├── guardrail.py                                           # Stage C: الجمل + NLI + القاعدة
│   ├── benchmark_a/ · benchmark_b/ · benchmark_c/             # بناء وتقييم
│   ├── ui/                   # app.py + medicine_check.py + leaflet_page.py + static/
│   └── smoke_test.py
├── docs/                     # التقرير (Chapters 1 لـ 6) + الـ validation + الـ annotation
├── explanation/              # شروحات للفريق + الإعلانات (مش جزء من النظام)
└── demo_site/                # نسخة عرض بالأجوبة المحفوظة (python src/ui/build_demo.py)
```

---

## 📝 ملاحظات

- 🔐 **الـ repo لازم يضل خاص:** حقوق النشرات لأصحابها (emc).
- 🗄️ الداتابيس مش بالمشروع: PostgreSQL + pgvector جوّا WSL.
- 🧹 قبل الـ NLI كل جملة بتنظّف (`ClaimDecomposer`): بتنشال "According to Passage 2"، وجملة الأمر بتصير خبرية ("Store below 30°C" ← "You should store it below 30°C")، لأنه الـ NLI بيعطي الأمر entailment ≈ 0. الجملة الأصلية هي اللي بتنعرض، والنشرة ما بتتغيّر.
- 🧑‍⚕️ النظام prototype بحثي: ما بيشخّص ولا بيوصف علاج، ومش بديل عن الصيدلاني أو الدكتور.
