# خطوات حلا: نعيد فحص B و C على اللابتوب تبعك 🛡️

**الهدف:** نتأكد إنه الـ guardrail بيعطي **نفس النتيجة** على جهاز تاني.
**ما رح تغيّري أو تمسحي** أي ملف رسمي، والنتيجة بتنحفظ بملف باسمك.

⏱️ **الوقت:** حوالي **ساعتين** (بتقدري توقفيه وترجعي تكمّليه).
🌐 **أول مرة** بدها إنترنت لتنزّل الـ model (حوالي 700 MB).

---

## 1️⃣ جيبي آخر نسخة من الكود
افتحي **PowerShell** بمجلد المشروع، واكتبي سطر سطر:

```powershell
git add -A
```
```powershell
git commit -m "my work before checking B and C"
```
```powershell
git fetch origin
```
```powershell
git checkout maria
```
```powershell
git pull origin maria
```

(أول سطرين بيحفظوا شغلك على `7la` عشان ما يضيع إشي. إذا قالك "nothing to commit"، عادي كمّلي.)

## 2️⃣ شغّلي الفحص
```powershell
conda activate trustmed_env
```
```powershell
python -X utf8 src/benchmark_b/check_on_another_laptop.py --name hala
```

رح تشوفي سطور زي هيك:
```
  200/11606   about 120 min left
```
- خلي اللابتوب **موصول عالشاحن** 🔌
- إذا سكّر أو وقف: **شغّلي نفس السطر كمان مرة**، بيكمّل من وين وقف ✅

## 3️⃣ لما يخلص (بيكتب ✅ done)
```powershell
python -X utf8 src/benchmark_b/check_on_another_laptop.py --name hala --compare
```

**صوّري الشاشة 📸 وابعتيها لماريا.**
إذا طلع `✅ the same results` يعني **كل إشي تمام** 🎉

## 4️⃣ ارجعي لفرعك
```powershell
git checkout 7la
```

---

❓ إذا طلع أي **error** أحمر: صوّريه وابعتيه لماريا، وما تجرّبي تصلحيه.
