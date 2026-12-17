# D:\Trustmed\src\build_corpus.py
# =====================================================================
# TrustMed — builds the final knowledge base (Section 3.3 of the proposal)
#
# What it does:
#   1) moves the old leaflet folder to an archive (nothing is deleted)
#   2) makes a new folder with 40 leaflets = 40 different medicines in 32 classes (Table 3.1 + the November 2026 expansion)
#        - 12 of the old leaflets (for each repeated medicine we kept the newest)
#        - 8 new leaflets: another medicine from the same therapeutic class
#        - 20 leaflets from 20 new classes (November 2026, approved by the supervisor: 6, then 5, then 9, to reach 40)
#   3) writes manifest.csv with every field required by §3.3.2
#   4) writes excluded_leaflets.csv: what was removed and why (§3.3.1: "the choice is recorded")
#
# How we choose between two leaflets of the same medicine: the one with the newer revision date.
#
# Usage:   python src/build_corpus.py
# Then:    python src/ingestion.py   and   python src/populate_postgres.py
#
# ⚠️ Do not run download_all_leaflets.py after this script: it brings the duplicate leaflets back.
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
# The leaflets. Every detail was checked on the emc pages (2 November 2026).
# old_file = the file name in the old folder (for leaflets we kept) or None (new leaflet)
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

    # =================================================================
    # Corpus expansion (November 2026, approved by the supervisor): 6 leaflets from 6 new classes.
    # The aim is more variety (§3.3.1) and interactions with medicines already in the corpus, so retrieval is harder and more realistic.
    # Same rule: among the candidates that passed the check (readable text + all six sections), the newest revision.
    # All details come from the emc pages (PIL + SmPC section 7/8), read on 9 November 2026.
    # =================================================================
    # ---- Thyroid hormone (1) ----
    dict(file="levothyroxine.pdf", old_file=None, emc_id=5682,
         medicine_name="Levothyroxine 50 and 100 micrograms Tablets", strength="50 micrograms; 100 micrograms",
         form="Tablet", active_substance="levothyroxine sodium (anhydrous)", therapeutic_class="Thyroid hormone",
         mah="Mercury Pharma Group Ltd (ADVANZ Pharma)", pl_number="PL 10972/0032", revision_date="October 2026",
         note="Corpus expansion (11/2026). Most recent of the checked candidates: emc 12781 (Glenmark, March 2025), "
              "emc 6441 (Wockhardt, 04/2023). PL number from section 8 of the SmPC of emc product 5682 "
              "(the 100 micrograms strength); the leaflet covers both strengths. "
              "Why: dose timing (empty stomach) and interactions with calcium and iron"),
    # ---- Corticosteroid (1) ----
    dict(file="prednisolone.pdf", old_file=None, emc_id=102585,
         medicine_name="Prednisolone 5 mg Soluble Tablets", strength="5 mg", form="Soluble tablet",
         active_substance="prednisolone", therapeutic_class="Corticosteroid",
         mah="Milpharm Limited", pl_number="PL 16363/0794", revision_date="10/2025",
         front_matter="index",
         note="Corpus expansion (11/2026). Chosen over Prednesol (emc 14675, March 2024) and Phoenix prednisolone "
              "(emc 11713, June 2020): more recent. Front 'headlines' box indexed after manual inspection (§3.4): "
              "it says 'You may need to reduce the dose gradually' and 'Don't stop taking this medicine without "
              "talking to your doctor', which sections 1-6 do not say in these words. "
              "Why: gradual dose reduction, steroid card, conditional warnings"),
    # ---- Macrolide antibiotic (1) ----
    dict(file="clarithromycin.pdf", old_file=None, emc_id=7085,
         medicine_name="Clarithromycin 250 mg and 500 mg film-coated tablets", strength="250 mg; 500 mg",
         form="Film-coated tablet", active_substance="clarithromycin", therapeutic_class="Macrolide antibiotic",
         mah="Milpharm Limited", pl_number="PL 16363/0413", revision_date="10/2026",
         note="Corpus expansion (11/2026). Chosen over emc 10640 (03/2024) and emc 14997 (KRKA, 08/2023): more recent. "
              "PL number from the SmPC of emc product 7085 (250 mg); the leaflet covers 250 mg and 500 mg. "
              "Why: dense interactions, including simvastatin and atorvastatin, which are in the corpus"),
    # ---- Antiplatelet (1) ----
    dict(file="clopidogrel.pdf", old_file=None, emc_id=5207,
         medicine_name="Clopidogrel 75 mg film-coated tablets", strength="75 mg", form="Film-coated tablet",
         active_substance="clopidogrel", therapeutic_class="Antiplatelet",
         mah="Milpharm Limited", pl_number="PL 16363/0391", revision_date="10/2025",
         note="Corpus expansion (11/2026). Chosen over emc 2147 (February 2025), emc 15874 (February 2024) and "
              "emc 14736 (KRKA, 10/2023): more recent. "
              "Why: bleeding warnings and interactions with omeprazole, warfarin, aspirin and NSAIDs in the corpus"),
    # ---- Opioid analgesic (1) ----
    dict(file="tramadol.pdf", old_file=None, emc_id=14589,
         medicine_name="Tramadol Hydrochloride 50 mg Capsules", strength="50 mg", form="Capsule, hard",
         active_substance="tramadol hydrochloride", therapeutic_class="Opioid analgesic",
         mah="Amarox Limited", pl_number="PL 49445/0117", revision_date="10/2026",
         note="Corpus expansion (11/2026). Chosen over Brown & Burk tramadol (emc 11799, 01/2026) and emc 7123 "
              "(10/2025): more recent. "
              "Why: addiction and maximum-dose warnings, serotonin interaction with sertraline and fluoxetine"),
    # ---- Loop diuretic (1) ----
    dict(file="furosemide.pdf", old_file=None, emc_id=12129,
         medicine_name="Furosemide 40 mg tablets", strength="40 mg", form="Tablet",
         active_substance="furosemide", therapeutic_class="Loop diuretic",
         mah="Ipca Laboratories UK Ltd", pl_number="PL 28278/0014", revision_date="05/2025",
         note="Corpus expansion (11/2026). Plain furosemide; the co-amilofruse products returned by the emc search "
              "(emc 597, 598, 2374, 2380, 2674, 14299) are furosemide + amiloride combinations and were not used. "
              "Same leaflet and revision as the 20 mg product (emc 14911). "
              "Why: dehydration, potassium and blood-pressure warnings"),
    # ---- Second expansion (November 2026): 5 more new classes → 31 leaflets ----
    # ---- Bisphosphonate (1) ----
    dict(file="alendronic_acid.pdf", old_file=None, emc_id=100151,
         medicine_name="Alendronic Acid 70 mg Tablets", strength="70 mg", form="Tablet",
         active_substance="alendronic acid (as sodium alendronate)", therapeutic_class="Bisphosphonate",
         mah="Generics (U.K.) Limited t/a Viatris", pl_number="PL 04569/0625", revision_date="05/2026",
         note="Corpus expansion (11/2026). Chosen over emc 5206 (01/2026): more recent; emc 101969 PDF not "
              "available (HTTP 404). Why: strict administration (full glass of water, stay upright 30 minutes), "
              "once-weekly dosing"),
    # ---- Antimetabolite (DMARD) (1) ----
    dict(file="methotrexate.pdf", old_file=None, emc_id=9945,
         medicine_name="Methotrexate 2.5 mg Tablets", strength="2.5 mg", form="Tablet",
         active_substance="methotrexate", therapeutic_class="Antimetabolite (DMARD)",
         mah="Cipla (EU) Limited", pl_number="PLGB 36390/0387", revision_date="10/2026",
         note="Corpus expansion (11/2026). Chosen over Mercury methotrexate (emc 511, September 2026) and emc 11716 "
              "(April 2022): more recent; emc 4608 PDF not available (HTTP 404). Why: once-weekly dosing (taking it "
              "daily is a serious error), pregnancy contraindication, interactions with NSAIDs in the corpus"),
    # ---- Antiepileptic (1) ----
    dict(file="lamotrigine.pdf", old_file=None, emc_id=8564,
         medicine_name="Lamotrigine Mylan 25 mg, 50 mg, 100 mg and 200 mg Tablets",
         strength="25 mg; 50 mg; 100 mg; 200 mg", form="Tablet", active_substance="lamotrigine",
         therapeutic_class="Antiepileptic", mah="Generics [UK] Limited t/a Mylan",
         pl_number="PL 04569/0616-0619", revision_date="07/2026",
         note="Corpus expansion (11/2026). Same revision as Milpharm lamotrigine (emc 4736/4739, 07/2026); this one "
              "chosen because the Milpharm PDF has print-artwork text ('Pharmacode position...') inside the sections "
              "(§3.4). PL numbers from section 8 of the SmPC of emc product 8564: PL 04569/0616 to 0619, one per "
              "strength (written as a range to fit the database column). "
              "Why: serious rash warning, gradual dose increase, pregnancy and contraceptive interactions"),
    # ---- Beta-blocker (1) ----
    dict(file="bisoprolol.pdf", old_file=None, emc_id=14905,
         medicine_name="Bisoprolol 5 mg and 10 mg film-coated tablets", strength="5 mg; 10 mg",
         form="Film-coated tablet", active_substance="bisoprolol fumarate", therapeutic_class="Beta-blocker",
         mah="Ipca Laboratories UK Ltd", pl_number="PL 28278/0009", revision_date="10/2025",
         note="Corpus expansion (11/2026). Replaces Flamingo bisoprolol (emc 14148, 10/2026), which failed extraction "
              "validation (§3.4): its two-sided print layout put sections 5-6 before section 1, so sections 1-4 "
              "could not be found. Chosen over emc 465 (08/2025): more recent. PL number from the SmPC of emc "
              "product 14905 (5 mg); the leaflet covers 5 mg and 10 mg. "
              "Why: do not stop suddenly, caution with asthma (salbutamol in the corpus), heart conditions"),
    # ---- Azole antifungal (1) ----
    dict(file="fluconazole.pdf", old_file=None, emc_id=4437,
         medicine_name="Fluconazole 50 mg, 200 mg Capsules", strength="50 mg; 200 mg", form="Capsule, hard",
         active_substance="fluconazole", therapeutic_class="Azole antifungal",
         mah="Sun Pharma UK Limited", pl_number="PL 14894/0143", revision_date="January 2024",
         note="Corpus expansion (11/2026). Same revision as the 150 mg leaflet (emc 4438); this one chosen for its "
              "wider indications and dose table. PL number from the SmPC of emc product 4437 (50 mg); the leaflet "
              "covers 50 mg and 200 mg. Why: dense interactions with warfarin, simvastatin, atorvastatin, "
              "clopidogrel and other corpus medicines"),
    # =================================================================
    # Third expansion (November 2026, the supervisor asked for about 40 leaflets): 9 new classes → 40 leaflets, 32 classes.
    # Same rule: among the candidates that passed the check (all six sections + readable text), the newest revision.
    # The details come from the emc pages (PIL + SmPC section 7/8), read on 20 November 2026.
    # =================================================================
    # ---- Angiotensin II receptor blocker (1) ----
    dict(file="losartan.pdf", old_file=None, emc_id=13601,
         medicine_name="Losartan potassium 25 mg, 50 mg and 100 mg film-coated tablets",
         strength="25 mg; 50 mg; 100 mg", form="Film-coated tablet", active_substance="losartan potassium",
         therapeutic_class="Angiotensin II receptor blocker", mah="Amarox Limited", pl_number="PL 49445/0043",
         revision_date="06/2026",
         note="Corpus expansion to 40 (11/2026). Most recent of the losartan leaflets screened (emc 15462 February "
              "2026, 101266 06/2025, 7060-7062 01/2025, 101967 January 2025, 14493 05/2021). PL number from the SmPC "
              "of emc product 13601 (100 mg); the leaflet covers 25, 50 and 100 mg. "
              "Why: pregnancy warning, potassium, interactions with NSAIDs in the corpus"),
    # ---- Thiazide-like diuretic (1) ----
    dict(file="indapamide.pdf", old_file=None, emc_id=4188,
         medicine_name="Indapamide 2.5mg Tablets", strength="2.5 mg", form="Film-coated tablet",
         active_substance="indapamide hemihydrate", therapeutic_class="Thiazide-like diuretic",
         mah="Zentiva Pharma UK Limited", pl_number="PL 17780/0111", revision_date="February 2024",
         note="Corpus expansion to 40 (11/2026). emc 14345 (December 2025) is more recent but failed extraction "
              "validation (§3.4, see excluded_leaflets.csv). Chosen over Krka indapamide 1.5 mg prolonged-release "
              "(emc 14490, June 2022): more recent. The emc search returned no bendroflumethiazide leaflet. "
              "Why: potassium and sodium warnings, interaction with lithium"),
    # ---- Tetracycline antibiotic (1) ----
    dict(file="doxycycline.pdf", old_file=None, emc_id=13082,
         medicine_name="Doxycycline 50 mg and 100 mg Capsules", strength="50 mg; 100 mg", form="Capsule, hard",
         active_substance="doxycycline (as hyclate)", therapeutic_class="Tetracycline antibiotic",
         mah="Waymade Plc t/a Sovereign Medical", pl_number="PL 06464/3107-3108", revision_date="January 2026",
         note="Corpus expansion to 40 (11/2026). The only doxycycline leaflet the emc search returned (same leaflet "
              "as emc 13081, 50 mg). PL numbers from the leaflet, one per strength (written as a range to fit the "
              "database column). Why: how to take it (upright, with water), sun sensitivity, antacids and iron"),
    # ---- Nitrofuran antibiotic (1) ----
    dict(file="nitrofurantoin.pdf", old_file=None, emc_id=13236,
         medicine_name="Nitrofurantoin 50 mg and 100 mg hard capsules", strength="50 mg; 100 mg",
         form="Capsule, hard", active_substance="nitrofurantoin", therapeutic_class="Nitrofuran antibiotic",
         mah="Generics (U.K.) Limited t/a Viatris", pl_number="PL 04569/2041", revision_date="October 2026",
         note="Corpus expansion to 40 (11/2026). Most recent of the plain nitrofurantoin leaflets screened (emc 12565 "
              "and 14473 September 2026, 15331 April 2026, 13762 09/2023, 3602 and 101006 May 2023). PL number from "
              "the SmPC of emc product 13236 (100 mg). Why: urinary infections, lung reactions, take with food"),
    # ---- Tricyclic antidepressant (1) ----
    dict(file="amitriptyline.pdf", old_file=None, emc_id=100840,
         medicine_name="Amitriptyline hydrochloride 10 mg, 25 mg and 50 mg film-coated tablets",
         strength="10 mg; 25 mg; 50 mg", form="Film-coated tablet", active_substance="amitriptyline hydrochloride",
         therapeutic_class="Tricyclic antidepressant", mah="Amarox Limited", pl_number="PL 49445/0217",
         revision_date="05/2025",
         note="Corpus expansion to 40 (11/2026). emc 10849-10851 (10/2026) are more recent but failed extraction "
              "validation (§3.4, see excluded_leaflets.csv). Chosen over emc 13493 (03/2025): more recent. PL number "
              "from the SmPC of emc product 100840 (10 mg). Why: nerve pain as well as depression, drowsiness, "
              "suicidal thoughts warning"),
    # ---- Gabapentinoid (1) ----
    dict(file="gabapentin.pdf", old_file=None, emc_id=4121,
         medicine_name="Gabapentin Milpharm 100 mg, 300 mg and 400 mg capsules, hard",
         strength="100 mg; 300 mg; 400 mg", form="Capsule, hard", active_substance="gabapentin",
         therapeutic_class="Gabapentinoid", mah="Milpharm Limited", pl_number="PL 16363/0285",
         revision_date="04/2026",
         note="Corpus expansion to 40 (11/2026). Most recent of the gabapentin leaflets screened (emc 14358 03/2026, "
              "4721 and 4734 tablets 01/2026, 100984 and 100986 May 2022). The dependence warning box before section "
              "1 is repeated in section 2, so the intro is not indexed. PL number from the SmPC of emc product 4121 "
              "(100 mg). Why: dependence warning, interactions with opioids (tramadol in the corpus)"),
    # ---- Xanthine oxidase inhibitor (1) ----
    dict(file="allopurinol.pdf", old_file=None, emc_id=13158,
         medicine_name="Allopurinol 100 mg and 300 mg tablets", strength="100 mg; 300 mg", form="Tablet",
         active_substance="allopurinol", therapeutic_class="Xanthine oxidase inhibitor",
         mah="Ipca Laboratories UK Ltd", pl_number="PL 28278/0035", revision_date="05/2025",
         note="Corpus expansion to 40 (11/2026). Amarox allopurinol (emc 15032, 08/2026) is more recent but failed "
              "extraction validation (§3.4, see excluded_leaflets.csv). Chosen over emc 100235 (November 2024) and "
              "Aspire 200 mg (emc 101170, February 2025, print-artwork text after section 6): more recent. PL number "
              "from the SmPC of emc product 13158 (100 mg). Why: gout, serious rash warning, warfarin interaction"),
    # ---- Leukotriene receptor antagonist (1) ----
    dict(file="montelukast.pdf", old_file=None, emc_id=2622,
         medicine_name="Montelukast 10 mg film-coated tablets", strength="10 mg", form="Film-coated tablet",
         active_substance="montelukast (as sodium)", therapeutic_class="Leukotriene receptor antagonist",
         mah="Sun Pharma UK Limited", pl_number="PL 14894/0580", revision_date="September 2026",
         note="Corpus expansion to 40 (11/2026). Most recent of the 10 mg leaflets screened (emc 1222, 9918 and 13555 "
              "06/2026, 3494 01/2024, 14561 March 2023); emc 101340 PDF not available (HTTP 404); 4 mg chewable "
              "tablets for children not used. Why: not for an acute asthma attack, mood and behaviour changes, aspirin"),
    # ---- Alpha-1 blocker (1) ----
    dict(file="tamsulosin.pdf", old_file=None, emc_id=2508,
         medicine_name="Tamsulosin hydrochloride SUN Pharma 400 micrograms prolonged-release hard capsules",
         strength="400 micrograms", form="Prolonged-release capsule, hard",
         active_substance="tamsulosin hydrochloride", therapeutic_class="Alpha-1 blocker",
         mah="Sun Pharma UK Limited", pl_number="PL 14894/0466", revision_date="October 2026",
         note="Corpus expansion to 40 (11/2026). Chosen over Zentiva tamsulosin (emc 9245, May 2024): more recent. "
              "Dutasteride/tamsulosin and solifenacin/tamsulosin combinations returned by the search were not used. "
              "Why: dizziness or fainting, cataract surgery warning, prostate"),
]

# Old leaflets that were removed, and why (§3.3.1)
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
    # Candidates checked during selection that failed extraction (not downloaded here, but they must be recorded: §3.4 "any exclusion is recorded")
    ("aspirin__candidate_emc1910.pdf (not downloaded)", 1910,
     "Candidate rejected during selection (§3.4): section headings do not use the standard EMA wording, so the "
     "six sections cannot be detected. Alliance aspirin (emc 8627) used instead"),
    ("gliclazide__candidate_emc13676.pdf (not downloaded)", 13676,
     "Candidate rejected during selection (§3.4): the PDF text could not be read. KRKA gliclazide (emc 14497) used instead"),
    ("tramadol__candidate_emc101106.pdf (not downloaded)", 101106,
     "Candidate rejected during selection (§3.4): only 3 of the 6 standard section headings could be detected. "
     "Amarox tramadol (emc 14589) used instead"),
    ("furosemide__candidate_emc11522.pdf (not downloaded)", 11522,
     "Candidate rejected during selection (§3.3.1): solution for injection, not an oral medicine. "
     "Ipca furosemide tablets (emc 12129) used instead"),
    ("bisoprolol__replaced_emc14148.pdf", 14148,
     "Failed extraction validation (§3.4): two-sided print layout; reading order put sections 5-6 before section 1, "
     "so sections 1-4 were not found. Replaced by Ipca bisoprolol (emc 14905)"),
    ("fluconazole__candidate_emc4720.pdf (not downloaded)", 4720,
     "Candidate rejected during selection (§3.4): single-page print artwork with a technical specification table, "
     "and no revision date could be read from the text. Sun Pharma fluconazole (emc 4437) used instead"),
    # Expansion to 40 (11/2026): candidates checked with ingestion.py and rejected (§3.4)
    ("indapamide__candidate_emc14345.pdf (not downloaded)", 14345,
     "Candidate rejected during selection (§3.4): sections 3 and 4 not found and a large unassigned text. "
     "Zentiva indapamide (emc 4188) used instead"),
    ("nitrofurantoin__candidate_emc102026.pdf (not downloaded)", 102026,
     "Candidate rejected during selection (§3.4): sections 2 and 6 not found. Viatris nitrofurantoin (emc 13236) used instead"),
    ("amitriptyline__candidate_emc10849.pdf (not downloaded)", 10849,
     "Candidate rejected during selection (§3.4): sections 4 and 5 not found (same leaflet as emc 10850 and 10851). "
     "Amarox amitriptyline (emc 100840) used instead"),
    ("amitriptyline__candidate_emc14334.pdf (not downloaded)", 14334,
     "Candidate rejected during selection (§3.4): sections 1 and 2 not found (same leaflet as emc 14335 and 14336). "
     "Amarox amitriptyline (emc 100840) used instead"),
    ("allopurinol__candidate_emc15032.pdf (not downloaded)", 15032,
     "Candidate rejected during selection (§3.4): a sentence inside section 3 ('...possible side effects. Your dose "
     "will be increased...') was detected as the section 4 heading. Ipca allopurinol (emc 13158) used instead"),
    ("allopurinol__candidate_emc14132.pdf (not downloaded)", 14132,
     "Candidate rejected during selection (§3.4): sections 1 to 4 not found. Ipca allopurinol (emc 13158) used instead"),
]

# Name and version of the PDF reader: the proposal (§3.4) asks for them in the manifest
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

    # 1) Archive the old folder (only once: an existing archive is never touched)
    if not os.path.exists(ARCHIVE_DIR) and os.path.exists(RAW_DIR):
        try:
            os.rename(RAW_DIR, ARCHIVE_DIR)
        except PermissionError:
            raise SystemExit("❌ Could not move the raw folder. Close any open PDF / Explorer window on it and run again.")
        print(f"📦 Old leaflets archived (nothing deleted):\n   {ARCHIVE_DIR}")
    os.makedirs(RAW_DIR, exist_ok=True)

    # 2) Prepare the leaflets
    print(f"\n📚 Building the corpus in: {RAW_DIR}\n")
    # A manifest from an earlier run tells us where each file came from (so a leaflet is replaced if its source changed)
    previous, previous_rows = {}, {}
    prev_path = os.path.join(RAW_DIR, "manifest.csv")
    if os.path.exists(prev_path):
        with open(prev_path, encoding="utf-8") as f:
            previous_rows = {r.get("filename"): r for r in csv.DictReader(f)}
        previous = {fn: r.get("source_url", "") for fn, r in previous_rows.items()}
    problems = []
    for i, item in enumerate(CORPUS, 1):
        dst = os.path.join(RAW_DIR, item["file"])
        url = EMC_PDF.format(item["emc_id"])
        tag = "kept" if item["old_file"] else "NEW "
        old_url = previous.get(item["file"], "")
        if is_valid_pdf(dst) and old_url and old_url != url:
            # The leaflet was replaced by another company's leaflet: the old one goes to the archive (it is not deleted)
            old_id = old_url.rsplit("pil.", 1)[-1].replace(".pdf", "")
            os.makedirs(ARCHIVE_DIR, exist_ok=True)
            stem = item["file"][:-4]
            shutil.move(dst, os.path.join(ARCHIVE_DIR, f"{stem}__replaced_emc{old_id}.pdf"))
            print(f"  ♻️  {item['file']}: replacing emc {old_id} -> emc {item['emc_id']} (old file archived)")
        if is_valid_pdf(dst):
            msg = "already in place"
        elif item["old_file"] and is_valid_pdf(os.path.join(ARCHIVE_DIR, item["old_file"])):
            shutil.copy2(os.path.join(ARCHIVE_DIR, item["old_file"]), dst)   # copy2 keeps the original file date
            msg = f"copied from {item['old_file']}"
        else:
            ok, info = download(url, dst)
            msg = f"downloaded ({info})" if ok else f"❌ DOWNLOAD FAILED ({info})"
            if not ok:
                problems.append((item["file"], url))
        print(f"  [{i:2d}/{len(CORPUS)}] {tag} {item['file']:30s} {msg}")

    # 3) The manifest (§3.3.2)
    rows = []
    for item in CORPUS:
        path = os.path.join(RAW_DIR, item["file"])
        if not is_valid_pdf(path):
            continue
        sha = sha256_of(path)
        prev_row = previous_rows.get(item["file"], {})
        if prev_row.get("download_date") and prev_row.get("sha256") == sha:
            # Same file as in an earlier run: keep its download date (do not put today's date on an old leaflet)
            download_date = prev_row["download_date"]
        elif item["old_file"]:
            # Original download date = the date of the old file
            download_date = datetime.date.fromtimestamp(os.path.getmtime(path)).isoformat()
        else:
            download_date = today
        rows.append({
            "filename": item["file"], "medicine_name": item["medicine_name"], "strength": item["strength"],
            "pharmaceutical_form": item["form"], "active_substance": item["active_substance"],
            "therapeutic_class": item["therapeutic_class"], "marketing_authorisation_holder": item["mah"],
            "pl_number": item["pl_number"], "revision_date": item["revision_date"],
            "source_url": EMC_PDF.format(item["emc_id"]), "emc_product_page": EMC_PAGE.format(item["emc_id"]),
            "download_date": download_date, "sha256": sha, "parser": PARSER,
            "front_matter": item.get("front_matter", ""),
            "selection_note": item["note"],
        })
    with open(os.path.join(RAW_DIR, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)

    # 4) Record of the removed leaflets + any other file that was in the old folder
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

    # 5) Summary
    classes = sorted({r["therapeutic_class"] for r in rows})
    substances = {r["active_substance"] for r in rows}
    print("\n" + "=" * 70)
    print(f"✅ Leaflets ready     : {len(rows)} / {len(CORPUS)}")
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
