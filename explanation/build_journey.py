# D:\Trustmed\explanation\build_journey.py
"""
Team study tool: turn explanation/journey/trace.json (from trace_one_question.py) into an Arabic
step-by-step story, explanation/journey/journey_of_a_question.html, then print it to PDF with Edge.

  python explanation/build_journey.py
"""
import html
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
J = os.path.join(HERE, "journey")
t = json.load(open(os.path.join(J, "trace.json"), encoding="utf-8"))
e = html.escape


def ex(text, n=None):
    s = text if n is None else (text[:n] + (" ..." if len(text) > n else ""))
    return f'<div class="ex">{e(s)}</div>'


def step(num, emoji, title, script, when, who, says, takes, gives, body, fact):
    tag = '<span class="tag once">مرة وحدة</span>' if when == "once" else '<span class="tag each">مع كل سؤال</span>'
    return f"""
<div class="step s{num}">
  <div class="head"><div class="badge">{emoji}</div>
    <div class="ht"><div class="stop">المحطة {num}</div><div class="title">{title}</div></div>{tag}</div>
  <div class="script">▶ {script}</div>
  <div class="bubble"><span class="who">{who}</span>{says}</div>
  <div class="io"><div class="pill in">📥 <b>بياخد:</b> {takes}</div><div class="pill out">📤 <b>بيطلّع:</b> {gives}</div></div>
  {body}
  <div class="fact">💡 <b>بتعرفي؟</b> {fact}</div>
</div>"""


m = t["manifest"]
g = t["gold_chunk"]
gen = t["generation"]
gr = t["guardrail"]
ret_rows = "".join(
    f'<tr{" class=hit" if c["has_answer"] or "during meals" in c["content"] else ""}><td>{i}</td><td>{e(c["section"])}</td>'
    f'<td>{c["page"]}</td><td>{c["similarity"]}</td>'
    f'<td>{"🎯 فيه الجواب" if c["has_answer"] or "during meals" in c["content"] else "—"}</td>'
    f'<td class="en small">{e(c["content"][:150])} ...</td></tr>'
    for i, c in enumerate(t["retrieved"], 1))
claim_rows = "".join(
    f'<tr><td class="en">{e(c["claim"])}</td><td>{c["E"]}</td><td>{c["C"]}</td><td>{c["N"]}</td>'
    f'<td>{e(c["status"])}</td></tr>' for c in gr["claims"])
sections = " · ".join(f"{e(k)}: {v}" for k, v in t["leaflet_sections"].items())

steps = [
    step(1, "📦", "نجيب النشرة ونسجّل معلوماتها", "src/build_corpus.py", "once",
         "📄 النشرة:", f"أنا نشرة {e(m['medicine_name'])}. نزّلوني من موقع emc، وسجّلوا بصمتي عشان إذا حدا غيّرني يعرفوا.",
         "رابط النشرة على موقع emc", "ملف PDF بـ <code>data/medical/raw/</code> + سطر بـ <code>manifest.csv</code>",
         f"""<table class="kv">
<tr><th>الملف</th><td class="en">{e(m["filename"])}</td></tr>
<tr><th>الدوا</th><td class="en">{e(m["medicine_name"])}</td></tr>
<tr><th>الفئة</th><td class="en">{e(m["therapeutic_class"])}</td></tr>
<tr><th>رقم الترخيص</th><td class="en">{e(m["pl_number"])}</td></tr>
<tr><th>تاريخ المراجعة</th><td class="en">{e(m["revision_date"])}</td></tr>
<tr><th>البصمة (SHA-256)</th><td class="en small">{e(m["sha256"][:32])}...</td></tr>
</table>""",
         "البصمة زي بصمة الإصبع: لو تغيّر حرف واحد بالملف، البصمة كلها بتتغيّر."),
    step(2, "🧹", "نقرأ الـ PDF وننظّفه ونقطّعه", "src/ingestion.py", "once",
         "📄 النشرة:", f"كنت PDF مكركب، أعمدة ورموز طباعة. هلأ صرت {t['leaflet_chunks']} قطعة مرتّبة 🧩",
         f'ملف الـ PDF ({t["pdf_pages"]} صفحات)', "مقاطع (chunks) بـ <code>trustmed_leaflets_chunks.json</code>",
         f"""<div class="ba"><div class="lbl before">😵 قبل (صفحة {t["pdf_raw"]["page"]} زي ما بتنقرأ)</div>{ex(t["pdf_raw"]["text"])}</div>
<p>السكريبت بيرتّب الأعمدة، بيشيل علامات الطباعة، بيلاقي الأقسام الستة، وبيقطّع كل قسم لمقاطع من 200 token بتتداخل بـ 40.</p>
<p>النشرة صارت <b>{t["leaflet_chunks"]} مقطع</b> ({sections}).</p>
<div class="ba"><div class="lbl after">😌 بعد: المقطع رقم {g["index_in_leaflet"] + 1}، {e(g["section"])}، صفحة {g["page"]}–{g["page_end"]}، {g["token_count"]} token</div>{ex(g["content"], 420)}</div>""",
         "الـ 40 نشرة كلهم صاروا 1,060 مقطع."),
    step(3, "🔢", "نحوّل كل مقطع لأرقام ونخزّنه", "src/populate_postgres.py", "once",
         "🧩 المقطع:", f"صرت {t['embedding']['dims']} رقم! هيك الكمبيوتر بيفهم <b>معناي</b>، مش بس كلماتي.",
         "المقاطع (JSON)", "جدول <code>leaflet_chunks</code> بـ PostgreSQL (داخل WSL)",
         f"""<p>موديل <span class="en">all-MiniLM-L6-v2</span> بيعمل هالتحويل (embedding). أول 6 أرقام لمقطعنا:</p>
{ex(str(t["embedding"]["first"]) + " ... (384 numbers)")}
<p>المقطع بيتخزّن مع: اسم الدوا، القسم، الصفحة، تاريخ المراجعة، ونسختين من الأرقام (عادية، ومع العنوان فوقها: فكرة حلا).</p>""",
         "جملتين معناهم قريب بيطلعلهم أرقام قريبة، حتى لو كلماتهم مختلفة."),
    step(4, "🔍", "المستخدم بيسأل، ومنلاقي أقرب مقاطع", "src/retrieval.py", "each",
         "🙋 السؤال:", "أنا وصلت! حوّلوني لأرقام كمان، ودوّروا على المقاطع اللي أرقامها قريبة من أرقامي.",
         f'السؤال + اسم الدوا (فلتر) + k = {t["k"]}', f'أقرب {t["k"]} مقاطع',
         f"""<div class="q">❓ {e(t["question"])}</div>
<table class="grid"><colgroup><col style="width:5%"><col style="width:12%"><col style="width:8%"><col style="width:10%"><col style="width:14%"><col style="width:51%"></colgroup><tr><th>#</th><th>القسم</th><th>صفحة</th><th>التشابه</th><th>فيه الجواب؟</th><th>بداية المقطع</th></tr>{ret_rows}</table>
<div class="box win">🎉 <b>البحث نجح!</b> المقطع الأول بيقول <span class="en">"swallow them during meals or with some milk or yogurt"</span>.</div>""",
         f"البحث كله أخد <b>{t['retrieval_sec']} ثانية</b> بس."),
    step(5, "🦙", "Llama بيكتب جواب من المقاطع بس", "src/generate.py", "each",
         "🦙 Llama:", "قرأت المقاطع التلاتة... بس ما لقيت الجواب 🤷",
         "السؤال + المقاطع + تعليمات ثابتة", "مسودة جواب (لسا ما بتوصل للمستخدم)",
         f"""<p><b>📜 التعليمات الثابتة (system prompt):</b></p>{ex(t["system_prompt"])}
<p><b>📨 كيف المقاطع بتوصله</b> (فوق كل مقطع: الدوا، القسم، الصفحة، تاريخ المراجعة):</p>{ex(t["context_as_sent"], 330)}
<p><b>✍️ جواب Llama:</b></p>{ex(gen["answer"])}
<div class="box oops">😬 <b>أوبس، هون الغلطة:</b> الجواب كان بالمقطع الأول، بس Llama (موديل صغير، 3B) ما ربط "empty stomach" بـ "during meals"، فحكى إنه النشرة ما بتقول.</div>""",
         f"هاي أبطأ محطة بالرحلة: <b>{gen['total_sec']} ثانية</b>. قرأ {gen['prompt_tokens']} token بـ {gen['reading_sec']} ثانية، وكتب {gen['answer_tokens']} token بـ {gen['writing_sec']} ثانية."),
    step(6, "🛡️", "الفاحص بيفحص كل جملة", "src/guardrail.py", "each",
         "🛡️ الفاحص:", "ولا جملة مدعومة من النشرة؟ يبقى الجواب ما بيطلع. الأمان أول!",
         "مسودة الجواب + نفس المقاطع", "قرار: ينشر الجواب مع المصادر، أو يرفض برسالة ثابتة",
         f"""<div class="mini">
<div><span class="n">1</span> بيقطّع الجواب لجمل (claims) بـ spaCy.</div>
<div><span class="n">2</span> بيفحص كل جملة مقابل كل مقطع بـ <span class="en">DeBERTa-v3</span>: <b>E</b> المقطع بيدعمها، <b>C</b> بيناقضها، <b>N</b> ما بيحكي عنها.</div>
<div><span class="n">3</span> بيطبّق القاعدة (τe = {gr["thresholds"]["tau_e"]}، τc = {gr["thresholds"]["tau_c"]}): C عالي ← تناقض. E واطي ← غير كافي. غير هيك ← مدعوم.</div>
<div><span class="n">4</span> <b>الجواب بيطلع بس إذا كل جملة مدعومة.</b></div></div>
<table class="grid"><colgroup><col style="width:52%"><col style="width:10%"><col style="width:10%"><col style="width:10%"><col style="width:18%"></colgroup><tr><th>الجملة</th><th>E</th><th>C</th><th>N</th><th>الحالة</th></tr>{claim_rows}</table>
<p><b>القرار:</b> <span class="lab bad">⛔ {e(gr["final_action"])}</span>. المستخدم شاف:</p>{ex(gr["user_response"])}""",
         f"الفاحص بيقرر لكل جملة لحالها، مش للجواب كله مرة وحدة. وأخد {gr['latency_sec']:.1f} ثانية."),
]


def station(x, y, emoji, name, color):
    arabic = not name.isascii()
    fam, font = ("Segoe UI, Tahoma", 12) if arabic else ("Consolas, monospace", 10.5)
    return (f'<circle cx="{x}" cy="{y}" r="21" fill="#fff" stroke="{color}" stroke-width="4"/>'
            f'<text x="{x}" y="{y + 7}" text-anchor="middle" font-size="19">{emoji}</text>'
            f'<text x="{x}" y="{y + 40}" text-anchor="middle" font-size="{font}" font-family="{fam}" fill="#333">{name}</text>')


A, B = "#378ADD", "#1D9E75"
metro = f"""<svg class="metro" viewBox="0 0 680 270" xmlns="http://www.w3.org/2000/svg" direction="ltr">
<text x="670" y="22" text-anchor="end" font-size="13" font-weight="bold" fill="{A}">🔵 خط التجهيز (مرة وحدة)</text>
<line x1="70" y1="70" x2="580" y2="70" stroke="{A}" stroke-width="8" stroke-linecap="round"/>
{station(70, 70, "📦", "build_corpus.py", A)}{station(240, 70, "🧹", "ingestion.py", A)}
{station(410, 70, "🔢", "populate_postgres.py", A)}{station(580, 70, "🗄️", "PostgreSQL", A)}
<path d="M580 118 C 580 150, 200 140, 200 180" fill="none" stroke="#999" stroke-width="2" stroke-dasharray="5 4"/>
<text x="670" y="168" text-anchor="end" font-size="13" font-weight="bold" fill="{B}">🟢 خط السؤال (مع كل سؤال)</text>
<line x1="60" y1="210" x2="620" y2="210" stroke="{B}" stroke-width="8" stroke-linecap="round"/>
{station(60, 210, "🙋", "سؤال", B)}{station(200, 210, "🔍", "retrieval.py", B)}{station(340, 210, "🦙", "generate.py", B)}
{station(480, 210, "🛡️", "guardrail.py", B)}{station(620, 210, "🏁", "جواب أو رفض", B)}
</svg>"""

bench = """
<div class="bcards">
<div class="bc a"><div class="bt">🅰️ Benchmark A</div><div class="bd">300 جملة + مقطع. بيقيس الفاحص.</div>
<div class="bs"><b>بناء:</b> <code>src/benchmark_a/</code><span class="en small">select_evidence → build_candidates → select_candidates → make_sheets → sheets_to_xlsx → agreement → split</span></div>
<div class="bs"><b>تقييم:</b> <code>src/benchmark_a/evaluate/</code><span class="en small">score_pairs → select_on_dev → final_test</span></div></div>
<div class="bc b"><div class="bt">🅱️ Benchmark B</div><div class="bd">100 سؤال. بيقيس الرحلة كلها.</div>
<div class="bs"><b>بناء:</b> <code>src/benchmark_b/</code><span class="en small">build_benchmark_b → make_review_sheet</span></div>
<div class="bs"><b>تقييم:</b> الجاي 🔜<span class="en small">run_benchmark_b: retrieval + generate + guardrail</span></div></div>
<div class="bc c"><div class="bt">©️ Benchmark C</div><div class="bd">50 جواب فيهم أكتر من جملة.</div>
<div class="bs">لسا ما انعمل: بيطلع من أجوبة B ⏳</div></div>
<div class="bc t"><div class="bt">🔧 فحص سريع</div><div class="bd">مش للنتائج، بس عشان نعرف إذا إشي انكسر.</div>
<div class="bs"><span class="en small">smoke_test.py · retrieval_check.py</span></div></div>
</div>"""

tree = """<pre class="tree">Trustmed/
├── src/                      ← the system + the benchmark-building scripts
│   ├── helpers/config.py     settings for everything
│   ├── build_corpus.py       ┐
│   ├── ingestion.py          │ Stage A (once)
│   ├── populate_postgres.py  ┘
│   ├── retrieval.py          ┐ Stage B (each question)
│   ├── generate.py           ┘
│   ├── guardrail.py          ─ Stage C (each question)
│   ├── smoke_test.py · retrieval_check.py · inspect_postgres.py · generate_speed_test.py   (tools)
│   ├── benchmark_a/          building Benchmark A
│   │   └── evaluate/         scoring Benchmark A   ← now next to its build scripts
│   └── benchmark_b/          building Benchmark B
├── data/                     leaflets, chunks, benchmarks (results go in data/benchmarks/…/results)
├── docs/                     chapter 4, validation, annotation guide
├── explanation/              team study material (this document)
├── notebooks/                the two old notebooks
├── archive/                  download_all_leaflets.py · postgres_chunks_inspection.csv (old, don't run)
└── README.md · requirements.txt</pre>"""

proposal = """<pre class="tree good">Trustmed/
├── src/
│   ├── stage_a/   build_corpus.py · ingestion.py · populate_postgres.py
│   ├── stage_b/   retrieval.py · generate.py
│   ├── stage_c/   guardrail.py
│   ├── helpers/   config.py
│   └── tools/     smoke_test.py · retrieval_check.py · inspect_postgres.py · generate_speed_test.py
├── benchmarks/
│   ├── a/  build/ (select_evidence ... split)  ·  evaluate/ (score_pairs ... final_test)
│   ├── b/  build/ · evaluate/
│   └── c/
├── app/           the interface (later)
├── notebooks/     the two old notebooks
├── data/ · docs/ · explanation/
└── README.md</pre>"""

CSS = """
@page { size: A4; margin: 13mm 13mm; }
* { -webkit-print-color-adjust: exact; print-color-adjust: exact; box-sizing: border-box; }
body { font-family: "Segoe UI", Tahoma, Arial, sans-serif; font-size: 10.5pt; line-height: 1.7; color: #222; margin: 0; }
html, body { max-width: 100%; overflow-x: hidden; }
.en { direction: ltr; unicode-bidi: embed; } .small { font-size: 8.5pt; }
code { direction: ltr; unicode-bidi: embed; background: #f1f1f1; padding: 0 4px; border-radius: 3px; font-size: 9.5pt; }
.cover { background: linear-gradient(135deg, #3c3489 0%, #185fa5 55%, #0f6e56 100%); color: #fff; border-radius: 18px; padding: 22px 24px 18px; }
.cover h1 { font-size: 25pt; margin: 0; line-height: 1.3; } .cover .sub { opacity: .9; font-size: 11pt; }
.cover .em { font-size: 34pt; float: left; line-height: 1; }
.hero { display: flex; gap: 12px; align-items: center; background: #fff8e1; border: 2px dashed #ef9f27; border-radius: 16px; padding: 10px 14px; margin: 14px 0 6px; }
.hero .face { font-size: 38pt; line-height: 1; }
.hero .q2 { direction: ltr; unicode-bidi: embed; font-weight: bold; color: #854f0b; }
h2 { font-size: 15pt; color: #3c3489; margin: 20px 0 6px; break-after: avoid; page-break-after: avoid; }
h2 .chip { display: inline-block; background: #eeedfe; border-radius: 12px; padding: 0 12px; }
.metro { width: 100%; height: auto; background: #fbfbfd; border: 1px solid #e3e3ea; border-radius: 14px; margin: 4px 0; }
.step { --c: #534ab7; --bg: #eeedfe; border: 2px solid var(--bg); border-right: 8px solid var(--c); border-radius: 14px; padding: 10px 14px; margin: 12px 0; page-break-inside: avoid; }
.s1 { --c: #534ab7; --bg: #eeedfe; } .s2 { --c: #d85a30; --bg: #faece7; } .s3 { --c: #0f6e56; --bg: #e1f5ee; }
.s4 { --c: #185fa5; --bg: #e6f1fb; } .s5 { --c: #d4537e; --bg: #fbeaf0; } .s6 { --c: #3b6d11; --bg: #eaf3de; }
.head { display: flex; align-items: center; gap: 10px; }
.badge { font-size: 22pt; width: 52px; height: 52px; border-radius: 50%; background: var(--bg); display: flex; align-items: center; justify-content: center; }
.stop { font-size: 8.5pt; color: var(--c); font-weight: bold; letter-spacing: .5px; }
.title { font-size: 13pt; font-weight: bold; line-height: 1.3; }
.tag { font-size: 8.5pt; padding: 2px 10px; border-radius: 10px; margin-right: auto; font-weight: bold; }
.tag.once { background: #e6f1fb; color: #0c447c; } .tag.each { background: #e1f5ee; color: #085041; }
.script { direction: ltr; text-align: left; font-family: Consolas, monospace; color: var(--c); font-weight: bold; margin: 6px 0 2px; }
.bubble { position: relative; background: var(--bg); border-radius: 14px; padding: 7px 12px; margin: 8px 0 10px; }
.bubble:after { content: ""; position: absolute; top: -8px; right: 24px; border: 8px solid transparent; border-top: 0; border-bottom-color: var(--bg); }
.who { font-weight: bold; color: var(--c); margin-left: 6px; }
.io { display: flex; gap: 8px; } .pill { flex: 1; border-radius: 10px; padding: 4px 10px; font-size: 9.5pt; background: #f6f6f8; }
table { border-collapse: collapse; width: 100%; margin: 6px 0; table-layout: fixed; } td { overflow-wrap: anywhere; }
th, td { border: 1px solid #ddd; padding: 4px 6px; vertical-align: top; text-align: right; }
th { background: #f3f3f7; white-space: nowrap; } .kv th { width: 130px; }
tr.hit td { background: #eaf3de; }
.ex { overflow-wrap: anywhere; word-break: break-word; direction: ltr; text-align: left; background: #f6f6f6; border-radius: 8px; padding: 6px 9px; margin: 4px 0; font-size: 9pt; font-family: Consolas, monospace; white-space: pre-wrap; }
.ba .lbl { font-weight: bold; font-size: 9.5pt; margin-top: 6px; } .before { color: #a32d2d; } .after { color: #0f6e56; }
.q { font-size: 12pt; direction: ltr; text-align: left; background: #fff8e1; border-radius: 10px; padding: 6px 12px; font-weight: bold; }
.box { border-radius: 10px; padding: 7px 12px; margin: 8px 0; } .win { background: #eaf3de; } .oops { background: #fcebeb; } .info { background: #eef2f8; }
.fact { border-top: 1px dashed var(--c); margin-top: 8px; padding-top: 5px; font-size: 9.5pt; color: #444; }
.lab { padding: 1px 10px; border-radius: 6px; color: #fff; font-weight: bold; } .bad { background: #c62828; }
.mini div { margin: 3px 0; } .mini span.n { display: inline-block; width: 20px; height: 20px; border-radius: 50%; background: var(--c); color: #fff; text-align: center; line-height: 20px; font-size: 9pt; margin-left: 6px; }
.score { display: flex; gap: 10px; margin: 8px 0; }
.card { flex: 1; text-align: center; border-radius: 14px; padding: 10px 6px; }
.card .big { font-size: 28pt; line-height: 1.1; } .card .nm { font-weight: bold; font-size: 11pt; } .card .why { font-size: 9pt; color: #444; }
.card.ok { background: #eaf3de; border: 2px solid #97c459; } .card.no { background: #fcebeb; border: 2px solid #f09595; }
.moral { background: #3c3489; color: #fff; border-radius: 14px; padding: 10px 16px; font-size: 11pt; margin: 10px 0; }
.lessons li { margin: 4px 0; }
.bcards { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.bc { border-radius: 14px; padding: 9px 12px; page-break-inside: avoid; } .bc.a { background: #eeedfe; } .bc.b { background: #e6f1fb; } .bc.c { background: #faeeda; } .bc.t { background: #f1efe8; }
.bt { font-weight: bold; font-size: 12pt; } .bd { font-size: 9.5pt; color: #444; margin-bottom: 4px; }
.bs { background: rgba(255,255,255,.7); border-radius: 8px; padding: 4px 8px; margin: 4px 0; font-size: 9.5pt; }
.bs .en { display: block; text-align: left; }
.tree { white-space: pre-wrap; overflow-wrap: anywhere; direction: ltr; text-align: left; background: #fcebeb; border: 2px solid #f7c1c1; border-radius: 12px; padding: 8px 10px; font-family: Consolas, monospace; font-size: 8.2pt; line-height: 1.35; page-break-inside: avoid; }
.tree.good { background: #eaf3de; border-color: #c0dd97; }
.lbl2 { font-weight: bold; font-size: 11pt; margin: 10px 0 4px; }
.opts { display: flex; gap: 10px; page-break-inside: avoid; } .opt { flex: 1; border-radius: 14px; padding: 8px 12px; background: #f6f6f8; border: 2px solid #e3e3ea; font-size: 9.8pt; }
.opt .ot { font-weight: bold; font-size: 11pt; }
.pb { page-break-before: always; }
"""

page = f"""<!DOCTYPE html><html lang="ar" dir="rtl"><head><meta charset="utf-8"><title>رحلة سؤال داخل TrustMed</title>
<style>{CSS}</style></head><body>
<div class="cover"><span class="em">🧳</span>
<h1>رحلة سؤال داخل TrustMed</h1>
<div class="sub">مغامرة سؤال صغير، من النشرة لحد الجواب. مثال حقيقي شغّلناه على اللابتوب، وكل الأرقام طالعة من التشغيل نفسه.</div></div>

<div class="hero"><div class="face">🙋</div><div>مرحبا! أنا السؤال: <span class="q2">{e(t["question"])}</span><br>
تعالي معي، رح أمرق على 6 محطات. كل محطة سكريبت. وبالآخر في <b>plot twist</b> 🎬</div></div>

<h2><span class="chip">🗺️ خريطة الرحلة</span></h2>
{metro}
<div class="box info">النظام 3 مراحل: <b>A</b> بتجهّز النشرات <b>مرة وحدة</b> (الخط الأزرق). <b>B</b> و <b>C</b> بيشتغلوا <b>مع كل سؤال</b> (الخط الأخضر). وكلهم بيقروا الإعدادات من <code>src/helpers/config.py</code>. ولا محطة بتطلع على الإنترنت وقت السؤال 🔒</div>

<h2><span class="chip">🔵 المرحلة A: التجهيز</span></h2>
{steps[0]}{steps[1]}{steps[2]}
<h2><span class="chip">🟢 المرحلتين B و C: لما حدا يسأل</span></h2>
{steps[3]}{steps[4]}{steps[5]}

<h2 class="pb"><span class="chip">🎬 نهاية القصة: مين نجح ومين فشل؟</span></h2>
<div class="score">
<div class="card ok"><div class="big">🔍</div><div class="nm">البحث ✅</div><div class="why">جاب المقطع الصح كأول نتيجة</div></div>
<div class="card no"><div class="big">🦙</div><div class="nm">Llama ❌</div><div class="why">الجواب قدامه، وحكى "ما بتقول"</div></div>
<div class="card ok"><div class="big">🛡️</div><div class="nm">الفاحص ✅</div><div class="why">ما في جملة مدعومة، فرفض</div></div>
</div>
<div class="moral">🧠 <b>الدرس:</b> النتيجة <b>آمنة بس مش مفيدة</b> (اسمها <span class="en">false rejection</span>). الفاحص بيمنع الغلط، بس ما بيصلّح الجواب الناقص.</div>
<ul class="lessons">
<li>عشان هيك <b>Benchmark B</b> بيقيس كل محطة لحالها: هل البحث جاب المقطع؟ هل Llama استعمله؟ هل الفاحص قرر صح؟</li>
<li>لو قسنا الجواب الأخير بس، كنا رح نفكر إنه البحث هو المشكلة. والحقيقة إنه Llama.</li>
</ul>

<h2><span class="chip">🧪 وين سكريبتات الـ Benchmarks</span></h2>
{bench}

<h2 class="pb"><span class="chip">🗂️ ترتيب الملفات</span></h2>
<div class="lbl2">✅ هلأ (بعد الترتيب الخفيف، 11/12)</div>
{tree}
<div class="box oops"><b>شو اتغيّر:</b>
<ul>
<li>تقييم Benchmark A صار جنب بنائه: <code>src/benchmark_a/evaluate/</code>.</li>
<li>الـ notebooks القديمة بـ <code>notebooks/</code>، والملفات القديمة بـ <code>archive/</code>.</li>
<li>لسا: ملفات النظام والأدوات كلهم بنفس <code>src/</code>. هاد بيتصلّح بالترتيب الكامل (بعدين).</li>
</ul></div>
<div class="lbl2">✨ الترتيب الكامل (لبعدين)</div>
{proposal}
<div class="opts">
<div class="opt"><div class="ot">🪶 الحل الخفيف ✅ انعمل</div>الملفات القديمة بـ <code>notebooks/</code> و <code>archive/</code>، وتقييم A جنب بنائه.</div>
<div class="opt"><div class="ot">🏗️ الترتيب الكامل</div>زي الشجرة الخضرا فوق. أنظف، بس لازم نغيّر المسارات بكل السكريبتات، بالـ README، وبجدول 4.2. والأحسن بعد دمج فروع حلا ولين.</div>
</div>
</body></html>"""

out_html = os.path.join(J, "journey_of_a_question.html")
open(out_html, "w", encoding="utf-8").write(page)
out_pdf = os.path.join(J, "journey_of_a_question.pdf")
edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
subprocess.run([edge, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={out_pdf}",
                "file:///" + out_html.replace("\\", "/")], capture_output=True)
print(out_pdf, os.path.exists(out_pdf))
