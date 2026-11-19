<div dir="rtl">

# تشغيل Ollama على Colab (للتجارب بس)

**ليش:** كتابة الجواب هي أبطأ خطوة، وعلى بعض الأجهزة بتاخد دقايق للسؤال. Colab فيه GPU مجاني، فبيكتب الجواب بثواني.
**الفكرة** من الحلقة 19 بسلسلة mini-RAG (أبو بكر سليمان): https://youtu.be/6zG4Idxldvg

**بس انتبهوا:**
- **للتجارب والفحص بس.** الأرقام اللي بتنكتب بالتقرير (RQ6) والـ demo بيشتغلوا على اللابتوب، لأنه المشروع مبني على إنه offline.
- **الـ GPU ممكن يكتب الجواب بكلام مختلف شوي** عن اللابتوب. فكل التقييم النهائي على جهاز واحد.
- **رابط ngrok عام:** أي حدا بيعرفه بيقدر يستعمل السيرفر وهو شغّال. ما تنشروه، وسكّروا الـ notebook لما تخلصوا.

البحث والداتابيس والـ guardrail بيضلّوا على جهازك. اللي بيروح على Colab هو الموديل اللي بيكتب الجواب بس.

## مرة وحدة: حساب ngrok
1. اعملي حساب مجاني على ngrok.com، وانسخي الـ authtoken من صفحة الحساب.
2. بـ Colab: من الشريط على اليسار افتحي 🔑 **Secrets**، وضيفي secret اسمه `colab-ngrok` وقيمته الـ authtoken.

## الأسهل: الـ notebook الجاهز
بـ Colab: **File ← Upload notebook**، واختاري `explanation/colab_ollama_server.ipynb`. بعدها **Runtime ← Run all**، والخطوة 4 بتطبعلك الرابط والأوامر اللي بتحطيها على جهازك. أو اعملي الخطوات بإيدك تحت.

## عرض السرعة قدام الدكتور
```
python explanation/compare_speed.py --colab https://xxxx.ngrok-free.dev
```
بيسأل نفس الـ 3 أسئلة مرة على اللابتوب ومرة على Colab، وبيطبع وقت كل خطوة وجدول مقارنة بالآخر. بدون `--colab` بيشتغل على اللابتوب بس.

## كل مرة: بـ Colab
**Runtime ← Change runtime type ← T4 GPU**، وبعدها شغّلي هالخلايا بالترتيب:

```python
!apt-get -qq install -y zstd pciutils lshw > /dev/null
!curl -fsSL https://ollama.com/install.sh | sh
!pip -q install pyngrok
```
(`zstd` بيلزم لفك ملفات Ollama، و `pciutils` و `lshw` عشان Ollama يلاقي الـ GPU.)

```python
!nohup bash -c "OLLAMA_HOST=0.0.0.0:11434 ollama serve" > /content/ollama.log 2>&1 &
!sleep 5 && ollama pull llama3.2:3b
```

```python
from google.colab import userdata
from pyngrok import ngrok, conf
conf.get_default().auth_token = userdata.get("colab-ngrok")
print(ngrok.connect(11434).public_url)
```

آخر خلية بتطبع رابط، مثل `https://xxxx.ngrok-free.app`. **لازم الموديل يكون `llama3.2:3b` بالزبط**، نفس اللي بالمشروع.

## على جهازك
**Windows (PowerShell):**
```
$env:TRUSTMED_OLLAMA_URL = "https://xxxx.ngrok-free.app"
python src/smoke_test.py
```

**WSL أو Linux:**
```
export TRUSTMED_OLLAMA_URL=https://xxxx.ngrok-free.app
python src/smoke_test.py
```

لما يشتغل صح، بيطبع `Connecting to REMOTE Ollama at https://...` مع تحذير إنه للتجارب بس.

## لما تخلصي
رجّعي على Ollama تبع جهازك:
- **PowerShell:** `Remove-Item Env:TRUSTMED_OLLAMA_URL`
- **WSL:** `unset TRUSTMED_OLLAMA_URL`

أو سكّري الـ terminal، والإعداد بيروح لحاله.

## إذا طلع خطأ
- **`endpoint ... is offline`:** الـ notebook وقف أو الرابط تغيّر. شغّلي آخر خلية بـ Colab من جديد، وخدي الرابط الجديد.
- **`model "llama3.2:3b" not found`:** خلية `ollama pull` ما خلصت. شغّليها من جديد.
- **`Could not reach Ollama at http://localhost:11434`:** المتغيّر مش محطوط، وOllama تبع جهازك مش شغّال.

</div>
