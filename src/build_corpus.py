# D:\Trustmed\src\build_corpus.py
# =====================================================================
# TrustMed — بناء الـ Knowledge Base النهائي (Section 3.3 of the proposal)
#
# شو بيعمل:
#   1) بينقل مجلد النشرات القديم لأرشيف (ما بيحذف إشي)
#   2) بيعمل مجلد جديد فيه 20 نشرة = 20 دوا مختلف (متل جدول 3.1 بالبروبوزل)
#        - 12 نشرة من القدام (من كل دوا مكرر خلّينا الأحدث)
#        - 8 نشرات جديدة: دوا تاني من نفس الفئة العلاجية
#   3) بيكتب manifest.csv فيه كل الحقول اللي طلبها §3.3.2
#   4) بيكتب excluded_leaflets.csv: شو انشال وليش (§3.3.1: "the choice is recorded")
#
# قاعدة الاختيار بين نشرتين لنفس الدوا: النشرة اللي تاريخ مراجعتها أحدث.
#
# التشغيل:   python src/build_corpus.py
# بعده:      python src/ingestion.py   ثم   python src/populate_postgres.py
#
# ⚠️ بعد هاد السكريبت ما تشغلي download_all_leaflets.py — هداك بيرجّع النشرات المكررة.
# =====================================================================
import os
import csv
import shutil
import hashlib
import datetime
import requests

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
if os.path.basename(BASE_DIR) == "src":
    BASE_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

_CAND_1 = os.path.join(BASE_DIR, "data", "medical", "raw")
_CAND_2 = os.path.join(BASE_DIR, "data", "raw_leaflets")
RAW_DIR = _CAND_1 if os.path.exists(_CAND_1) or not os.path.exists(_CAND_2) else _CAND_2
ARCHIVE_DIR = os.path.join(os.path.dirname(RAW_DIR), "raw_archive_before_corpus_fix")

EMC_PDF = "https://www.medicines.org.uk/emc/files/pil.{}.pdf"
EMC_PAGE = "https://www.medicines.org.uk/emc/product/{}/pil"
EMC_SMPC = "https://www.medicines.org.uk/emc/product/{}/smpc"
HEADERS = {"User-Agent": "Mozilla/5.0"}

# ---------------------------------------------------------------------
# الـ 20 نشرة. كل المعلومات تحققنا منها من صفحات emc (2 نوفمبر 2026).
# old_file = اسم الملف بالمجلد القديم (للنشرات اللي ضلت) أو None (نشرة جديدة)
# ---------------------------------------------------------------------
CORPUS = [
    # ---- Penicillin antibiotic (2) ----
    dict(file="amoxicillin.pdf", old_file="amoxicillin_2.pdf", emc_id=10638,
         medicine_name="Amoxicillin 250 mg & 500 mg Capsules", strength="250 mg; 500 mg", form="Capsule, hard",
         active_substance="amoxicillin (as trihydrate)", therapeutic_class="Penicillin antibiotic",
         mah="Brown & Burk UK Limited", pl_number="PL 25298/0089", revision_date="10/2025",
         note="Kept over amoxicillin_1.pdf (emc 526, revised 02/2025): more recent revision"),
    dict(file="phenoxymethylpenicillin.pdf", old_file=None, emc_id=15480,
         medicine_name="Phenoxymethylpenicillin 250 mg Tablets", strength="250 mg", form="Tablet",
         active_substance="phenoxymethylpenicillin (as potassium)", therapeutic_class="Penicillin antibiotic",
         mah="Flamingo Pharma (UK) Ltd", pl_number="PL 43461/0073", revision_date="October 2023",
         note="Second product for the class (Table 3.1); leaflet says 'last reviewed'"),
    # ---- Fluoroquinolone antibiotic (1) ----
    dict(file="ciprofloxacin.pdf", old_file="ciprofloxacin.pdf", emc_id=4346,
         medicine_name="Ciprofloxacin 250 mg and 500 mg Film-Coated Tablets", strength="250 mg; 500 mg",
         form="Film-coated tablet", active_substance="ciprofloxacin (as hydrochloride)",
         therapeutic_class="Fluoroquinolone antibiotic", mah="Sun Pharma UK Limited",
         pl_number="PL 14894/0023", revision_date="March 2026", note="Only product in class"),
    # ---- Analgesic and antipyretic (2) ----
    dict(file="paracetamol.pdf", old_file="paracetamol_1.pdf", emc_id=5164,
         medicine_name="Paracetamol 500 mg Tablets", strength="500 mg", form="Tablet",
         active_substance="paracetamol", therapeutic_class="Analgesic and antipyretic",
         mah="Zentiva Pharma UK Limited", pl_number="PL 17780/0069", revision_date="07/2025",
         note="Kept over paracetamol_2.pdf (emc 14044, revised 01/2025): more recent revision"),
    dict(file="aspirin.pdf", old_file=None, emc_id=8627,
         medicine_name="Aspirin 300 mg Gastro-resistant Tablets", strength="300 mg", form="Gastro-resistant tablet",
         active_substance="acetylsalicylic acid", therapeutic_class="Analgesic and antipyretic",
         mah="Alliance Pharmaceuticals Limited", pl_number="PL 16853/0063", revision_date="March 2025",
         note="Second product for the class. Aspirin is also an NSAID: class assignment to confirm with supervisor. "
              "(Boots aspirin, emc 1910, rejected: non-standard section headings)"),
    # ---- NSAID (2) ----
    dict(file="ibuprofen.pdf", old_file="ibuprofen_1.pdf", emc_id=7020,
         medicine_name="Ibuprofen 200 mg and 400 mg film-coated tablets", strength="200 mg; 400 mg",
         form="Film-coated tablet", active_substance="ibuprofen", therapeutic_class="NSAID",
         mah="Milpharm Limited", pl_number="PL 16363/0523", revision_date="10/2025",
         note="Kept over ibuprofen_2.pdf (emc 8086, revised October 2024): more recent revision"),
    dict(file="naproxen.pdf", old_file=None, emc_id=530,
         medicine_name="Naproxen Tablets BP 250 mg and 500 mg", strength="250 mg; 500 mg", form="Tablet",
         active_substance="naproxen", therapeutic_class="NSAID",
         mah="Milpharm Limited", pl_number="PL 16363/0657", revision_date="10/2025",
         note="Second product for the class (Table 3.1). Replaces Flamingo naproxen (emc 101273), "
              "which failed extraction validation (§3.4): its section 1 and 2 headings are graphics, not text"),
    # ---- Proton pump inhibitor (1) ----
    dict(file="omeprazole.pdf", old_file="omeprazole.pdf", emc_id=663,
         medicine_name="Omeprazole 10 mg / 20 mg / 40 mg Gastro-resistant Tablets", strength="10 mg; 20 mg; 40 mg",
         form="Gastro-resistant tablet", active_substance="omeprazole", therapeutic_class="Proton pump inhibitor",
         mah="Dexcel-Pharma Limited", pl_number="PL 14017/0042", revision_date="November 2025",
         note="Only product in class"),
    # ---- Statin (2) ----
    dict(file="atorvastatin.pdf", old_file="atorvastatin_2.pdf", emc_id=2587,
         medicine_name="Atorvastatin 10, 20, 30, 40, 60 and 80 mg film-coated tablets",
         strength="10 mg; 20 mg; 30 mg; 40 mg; 60 mg; 80 mg", form="Film-coated tablet",
         active_substance="atorvastatin (as calcium trihydrate)", therapeutic_class="Statin",
         mah="Milpharm Limited", pl_number="PL 16363/0513", revision_date="10/2025",
         note="Kept over atorvastatin_1.pdf (emc 13311, revised 10/2024): more recent revision. "
              "PL number from section 8 of the SmPC of emc product 2587 (the 60 mg strength); "
              "the leaflet covers all six strengths"),
    dict(file="simvastatin.pdf", old_file=None, emc_id=5686,
         medicine_name="Simvastatin 10, 20, 40 and 80 mg film-coated tablets", strength="10 mg; 20 mg; 40 mg; 80 mg",
         form="Film-coated tablet", active_substance="simvastatin", therapeutic_class="Statin",
         mah="Milpharm Limited", pl_number="PL 16363/0598", revision_date="05/2026",
         note="Second product for the class (Table 3.1)"),
    # ---- Antihypertensive (2) ----
    dict(file="ramipril.pdf", old_file="ramipril_1.pdf", emc_id=8066,
         medicine_name="Ramipril 1.25 mg, 2.5 mg, 5 mg and 10 mg Tablets", strength="1.25 mg; 2.5 mg; 5 mg; 10 mg",
         form="Tablet", active_substance="ramipril", therapeutic_class="Antihypertensive",
         mah="Zentiva Pharma UK Limited", pl_number="PL 17780/1028", revision_date="July 2026",
         note="Kept over ramipril_2.pdf (emc 4745, revised 10/2025): more recent revision"),
    dict(file="amlodipine.pdf", old_file=None, emc_id=2743,
         medicine_name="Amlodipine 5 mg and 10 mg Tablets", strength="5 mg; 10 mg", form="Tablet",
         active_substance="amlodipine (as besilate)", therapeutic_class="Antihypertensive",
         mah="Generics UK Ltd t/a Mylan", pl_number="PL 04569/1150", revision_date="06/2025",
         note="Second product for the class (Table 3.1)"),
    # ---- Oral anticoagulant (2) ----
    dict(file="warfarin.pdf", old_file="warfarin_1.pdf", emc_id=15258,
         medicine_name="Warfarin 0.5 mg Tablets", strength="0.5 mg", form="Tablet",
         active_substance="warfarin sodium", therapeutic_class="Oral anticoagulant",
         mah="Mercury Pharmaceuticals Ltd", pl_number="PL 12762/0017", revision_date="April 2026",
         note="Kept over warfarin_2.pdf (emc 4444, prepared 12/2021): more recent revision"),
    dict(file="apixaban.pdf", old_file=None, emc_id=100318,
         medicine_name="Apixaban 5 mg film-coated tablets", strength="5 mg", form="Film-coated tablet",
         active_substance="apixaban", therapeutic_class="Oral anticoagulant",
         mah="Zentiva Pharma UK Limited", pl_number="PL 17780/1188", revision_date="September 2026",
         note="Second product for the class (Table 3.1)"),
    # ---- Oral antidiabetic (2) ----
    dict(file="metformin.pdf", old_file="metformin_1.pdf", emc_id=10759,
         medicine_name="Metformin 500 mg and 850 mg film-coated Tablets", strength="500 mg; 850 mg",
         form="Film-coated tablet", active_substance="metformin hydrochloride", therapeutic_class="Oral antidiabetic",
         mah="Brown & Burk UK Ltd", pl_number="PL 25298/0050", revision_date="03/2025",
         note="Kept over metformin_2.pdf (emc 11980, revised September 2022): more recent revision"),
    dict(file="gliclazide.pdf", old_file=None, emc_id=14497,
         medicine_name="Gliclazide 60 mg modified-release tablets", strength="60 mg", form="Modified-release tablet",
         active_substance="gliclazide", therapeutic_class="Oral antidiabetic",
         mah="KRKA, d.d., Novo mesto", pl_number="PL 01656/0182", revision_date="06/2022",
         note="Second product for the class (Table 3.1). Zentiva gliclazide (emc 13829) rejected: discontinued; "
              "emc 13676 rejected: PDF text not readable"),
    # ---- Inhaled bronchodilator (1) ----
    dict(file="salbutamol.pdf", old_file="salbutamol.pdf", emc_id=6339,
         medicine_name="Easyhaler Salbutamol Sulfate 100 and 200 micrograms/dose inhalation powder",
         strength="100 micrograms/dose; 200 micrograms/dose", form="Inhalation powder",
         active_substance="salbutamol (as sulfate)", therapeutic_class="Inhaled bronchodilator",
         mah="Orion Corporation", pl_number="PL 27925/0002", revision_date="January 2026",
         note="Only product in class"),
    # ---- Antihistamine (1) ----
    dict(file="cetirizine.pdf", old_file="cetirizine.pdf", emc_id=12956,
         medicine_name="Cetirizine hydrochloride 10 mg film-coated tablets", strength="10 mg", form="Film-coated tablet",
         active_substance="cetirizine dihydrochloride", therapeutic_class="Antihistamine",
         mah="Milpharm Limited", pl_number="PL 16363/0464", revision_date="02/2024", note="Only product in class"),
    # ---- Antidepressant (SSRI) (2) ----
    dict(file="sertraline.pdf", old_file="sertraline_1.pdf", emc_id=4348,
         medicine_name="Sertraline 50 mg and 100 mg Film-coated Tablets", strength="50 mg; 100 mg",
         form="Film-coated tablet", active_substance="sertraline (as hydrochloride)",
         therapeutic_class="Antidepressant (SSRI)", mah="Sun Pharma UK Limited", pl_number="PL 14894/0113",
         revision_date="June 2026",
         note="Kept over sertraline_2.pdf (emc 3501, revised 07/2025): more recent revision"),
    dict(file="fluoxetine.pdf", old_file=None, emc_id=14304,
         medicine_name="Fluoxetine 20 mg Capsules", strength="20 mg", form="Capsule, hard",
         active_substance="fluoxetine (as hydrochloride)", therapeutic_class="Antidepressant (SSRI)",
         mah="Strides Pharma UK Ltd", pl_number="PL 13606/0146", revision_date="07/2022",
         front_matter="index",
         note="Second product for the class. Chosen over Milpharm fluoxetine (emc 11909, revised 12/2020): more recent. "
              "Front-page 'Eight important things' box indexed after manual inspection (§3.4): it states that fluoxetine "
              "is not for children and adolescents under 18, which sections 1-6 do not say"),
]

# النشرات القديمة اللي انشالت وليش (§3.3.1)
EXCLUDED = [
    ("amoxicillin_1.pdf", 526, "Duplicate active substance (amoxicillin). Kept amoxicillin_2.pdf: more recent revision (10/2025 vs 02/2025)"),
    ("paracetamol_2.pdf", 14044, "Duplicate active substance (paracetamol). Kept paracetamol_1.pdf: more recent revision (07/2025 vs 01/2025)"),
    ("ibuprofen_2.pdf", 8086, "Duplicate active substance (ibuprofen). Kept ibuprofen_1.pdf: more recent revision (10/2025 vs October 2024)"),
    ("atorvastatin_1.pdf", 13311, "Duplicate active substance (atorvastatin). Kept atorvastatin_2.pdf: more recent revision (10/2025 vs 10/2024)"),
    ("ramipril_2.pdf", 4745, "Duplicate active substance (ramipril). Kept ramipril_1.pdf: more recent revision (July 2026 vs 10/2025)"),
    ("warfarin_2.pdf", 4444, "Duplicate active substance (warfarin). Kept warfarin_1.pdf: more recent revision (April 2026 vs 12/2021)"),
    ("metformin_2.pdf", 11980, "Duplicate active substance (metformin). Kept metformin_1.pdf: more recent revision (03/2025 vs September 2022)"),
    ("sertraline_2.pdf", 3501, "Duplicate active substance (sertraline). Kept sertraline_1.pdf: more recent revision (June 2026 vs 07/2025)"),
    ("naproxen__replaced_emc101273.pdf", 101273,
     "Failed extraction validation (§3.4): section 1 and 2 headings are drawn as graphics, not text, so no parser "
     "(PyMuPDF or the pdfplumber fallback) can find them. Replaced by Milpharm naproxen (emc 530)"),
    # مرشحين انفحصوا وقت الاختيار وما نجحوا بالاستخراج (ما انزلوا عندك، بس لازم ينسجلوا: §3.4 "any exclusion is recorded")
    ("aspirin__candidate_emc1910.pdf (not downloaded)", 1910,
     "Candidate rejected during selection (§3.4): section headings do not use the standard EMA wording, so the "
     "six sections cannot be detected. Alliance aspirin (emc 8627) used instead"),
    ("gliclazide__candidate_emc13676.pdf (not downloaded)", 13676,
     "Candidate rejected during selection (§3.4): the PDF text could not be read. KRKA gliclazide (emc 14497) used instead"),
]

# اسم ونسخة أداة القراءة — البروبوزل (§3.4) بيطلب نسجلها بالـ manifest
try:
    import pymupdf
    PARSER = f"PyMuPDF {getattr(pymupdf, '__version__', '') or getattr(pymupdf, 'VersionBind', '')}".strip()
except Exception:  # noqa: BLE001
    PARSER = "PyMuPDF"

MANIFEST_FIELDS = ["filename", "medicine_name", "strength", "pharmaceutical_form", "active_substance",
                   "therapeutic_class", "marketing_authorisation_holder", "pl_number", "revision_date",
                   "source_url", "emc_product_page", "download_date", "sha256", "parser", "front_matter", "selection_note"]


def is_valid_pdf(path):
    if not os.path.exists(path) or os.path.getsize(path) < 10_000:
        return False
    with open(path, "rb") as f:
        return f.read(4) == b"%PDF"


def download(url, path):
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        if r.status_code == 200 and r.content[:4] == b"%PDF":
            with open(path, "wb") as f:
                f.write(r.content)
            return True, f"{len(r.content) // 1024} KB"
        return False, f"HTTP {r.status_code} / not a PDF"
    except Exception as e:  # noqa: BLE001
        return False, str(e)


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    today = datetime.date.today().isoformat()

    # 1) أرشفة المجلد القديم (مرة وحدة بس — إذا الأرشيف موجود ما منلمسه)
    if not os.path.exists(ARCHIVE_DIR) and os.path.exists(RAW_DIR):
        try:
            os.rename(RAW_DIR, ARCHIVE_DIR)
        except PermissionError:
            raise SystemExit("❌ Could not move the raw folder. Close any open PDF / Explorer window on it and run again.")
        print(f"📦 Old leaflets archived (nothing deleted):\n   {ARCHIVE_DIR}")
    os.makedirs(RAW_DIR, exist_ok=True)

    # 2) تجهيز الـ 20 نشرة
    print(f"\n📚 Building the corpus in: {RAW_DIR}\n")
    # إذا في manifest من تشغيل قبل، منعرف منه كل ملف من وين إجا (عشان نبدّل النشرة إذا تغيّر مصدرها)
    previous = {}
    prev_path = os.path.join(RAW_DIR, "manifest.csv")
    if os.path.exists(prev_path):
        with open(prev_path, encoding="utf-8") as f:
            previous = {r.get("filename"): r.get("source_url", "") for r in csv.DictReader(f)}
    problems = []
    for i, item in enumerate(CORPUS, 1):
        dst = os.path.join(RAW_DIR, item["file"])
        url = EMC_PDF.format(item["emc_id"])
        tag = "kept" if item["old_file"] else "NEW "
        old_url = previous.get(item["file"], "")
        if is_valid_pdf(dst) and old_url and old_url != url:
            # النشرة انبدلت بنشرة شركة تانية: القديمة بتروح على الأرشيف (ما بتنحذف)
            old_id = old_url.rsplit("pil.", 1)[-1].replace(".pdf", "")
            os.makedirs(ARCHIVE_DIR, exist_ok=True)
            stem = item["file"][:-4]
            shutil.move(dst, os.path.join(ARCHIVE_DIR, f"{stem}__replaced_emc{old_id}.pdf"))
            print(f"  ♻️  {item['file']}: replacing emc {old_id} -> emc {item['emc_id']} (old file archived)")
        if is_valid_pdf(dst):
            msg = "already in place"
        elif item["old_file"] and is_valid_pdf(os.path.join(ARCHIVE_DIR, item["old_file"])):
            shutil.copy2(os.path.join(ARCHIVE_DIR, item["old_file"]), dst)   # copy2 = نفس تاريخ الملف الأصلي
            msg = f"copied from {item['old_file']}"
        else:
            ok, info = download(url, dst)
            msg = f"downloaded ({info})" if ok else f"❌ DOWNLOAD FAILED ({info})"
            if not ok:
                problems.append((item["file"], url))
        print(f"  [{i:2d}/20] {tag} {item['file']:30s} {msg}")

    # 3) الـ manifest (§3.3.2)
    rows = []
    for item in CORPUS:
        path = os.path.join(RAW_DIR, item["file"])
        if not is_valid_pdf(path):
            continue
        if item["old_file"]:
            # تاريخ التنزيل الأصلي = تاريخ الملف القديم
            download_date = datetime.date.fromtimestamp(os.path.getmtime(path)).isoformat()
        else:
            download_date = today
        rows.append({
            "filename": item["file"], "medicine_name": item["medicine_name"], "strength": item["strength"],
            "pharmaceutical_form": item["form"], "active_substance": item["active_substance"],
            "therapeutic_class": item["therapeutic_class"], "marketing_authorisation_holder": item["mah"],
            "pl_number": item["pl_number"], "revision_date": item["revision_date"],
            "source_url": EMC_PDF.format(item["emc_id"]), "emc_product_page": EMC_PAGE.format(item["emc_id"]),
            "download_date": download_date, "sha256": sha256_of(path), "parser": PARSER,
            "front_matter": item.get("front_matter", ""),
            "selection_note": item["note"],
        })
    with open(os.path.join(RAW_DIR, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)

    # 4) سجل النشرات اللي انشالت + أي ملف تاني كان بالمجلد القديم
    excluded_rows = [{"filename": fn, "emc_id": eid, "reason": why} for fn, eid, why in EXCLUDED]
    if os.path.exists(ARCHIVE_DIR):
        known = {it["old_file"] for it in CORPUS if it["old_file"]} | {fn for fn, _, _ in EXCLUDED}
        known |= {fn for fn in os.listdir(ARCHIVE_DIR) if "__replaced_emc" in fn}
        for fn in sorted(os.listdir(ARCHIVE_DIR)):
            if fn.lower().endswith(".pdf") and fn not in known:
                excluded_rows.append({"filename": fn, "emc_id": "", "reason": "Earlier duplicate download, not part of the corpus"})
    with open(os.path.join(RAW_DIR, "excluded_leaflets.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "emc_id", "reason"])
        w.writeheader()
        w.writerows(excluded_rows)

    # 5) الملخص
    classes = sorted({r["therapeutic_class"] for r in rows})
    substances = {r["active_substance"] for r in rows}
    print("\n" + "=" * 70)
    print(f"✅ Leaflets ready     : {len(rows)} / 20")
    print(f"✅ Active substances  : {len(substances)} different (no duplicates)" if len(substances) == len(rows)
          else f"⚠️ Active substances : {len(substances)} for {len(rows)} leaflets — check duplicates!")
    print(f"✅ Therapeutic classes: {len(classes)}")
    print(f"📄 manifest.csv and excluded_leaflets.csv written in {RAW_DIR}")
    missing_pl = [r for r in rows if not r["pl_number"]]
    for r in missing_pl:
        smpc = EMC_SMPC.format(next(it["emc_id"] for it in CORPUS if it["file"] == r["filename"]))
        print(f"✍️  Fill pl_number for {r['filename']} in manifest.csv — see section 8 of: {smpc}")
    for fn, url in problems:
        print(f"❌ {fn}: open this link in your browser, save the PDF as {fn} in the raw folder, then run again:\n   {url}")
    if not problems:
        print("\n➡️  Next: python src/ingestion.py   then   python src/populate_postgres.py")


if __name__ == "__main__":
    main()
