trustmed/
│
├── data/
│   ├── raw_leaflets/          # ملفات الـ 20 نشرة طبية (PDFs)
│   ├── vector_db/             # مجلد قاعدة البيانات المحلية المحفوظة
│   └── benchmarks/            # ملفات التقييم (Benchmark A: 300 claims / Benchmark B: 100 Qs)
│
├── src/
│   ├── config.py              # الإعدادات: أسماء الموديلات، العتبات (tau_e=0.6, tau_c=0.3)
│   ├── ingestion.py           # دالة قراءة الـ PDF وتقطيعه لـ 200 توكن وحفظه في الـ DB
│   ├── retrieval.py           # استرجاع المقاطع الأكثر صلة (Top-3)
│   ├── llm.py                 # التواصل مع Llama 3.2 محلياً عبر Ollama
│   └── guardrail.py           # تقطيع spaCy وفحص DeBERTa-v3 وقاعدة القرار
│
├── evaluation/                # سكريبتات إخراج نتائج الفصل الخامس (Accuracy, F1, Latency)
│   ├── evaluate_guardrail.py
│   └── evaluate_retrieval.py
│
├── app.py                     # واجهة المستخدم التفاعلية (Streamlit)
├── TrustMed_Prototype.ipynb   # دفتر التجارب السريعة
└── requirements.txt           # قائمة المكتبات