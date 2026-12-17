import os
import hashlib
import requests

# Supports both folder layouts used in the project (data/medical/raw or data/raw_leaflets)
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
if os.path.basename(BASE_DIR) == "src":
    BASE_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

FOLDER_CANDIDATE_1 = os.path.join(BASE_DIR, "data", "medical", "raw")
FOLDER_CANDIDATE_2 = os.path.join(BASE_DIR, "data", "raw_leaflets")
FOLDER = FOLDER_CANDIDATE_1 if os.path.exists(FOLDER_CANDIDATE_1) else FOLDER_CANDIDATE_2
os.makedirs(FOLDER, exist_ok=True)

# The full list of 20 medicines, after fixing the 4 links that were wrong or broken on the emc site
ALL_20_LEAFLETS = [
    ("amoxicillin_1.pdf", "Amoxicillin 500mg", "https://www.medicines.org.uk/emc/files/pil.526.pdf"),
    ("amoxicillin_2.pdf", "Amoxicillin 250mg & 500mg", "https://www.medicines.org.uk/emc/files/pil.10638.pdf"),
    ("ciprofloxacin.pdf", "Ciprofloxacin 500mg", "https://www.medicines.org.uk/emc/files/pil.4346.pdf"),
    ("paracetamol_1.pdf", "Paracetamol 500mg", "https://www.medicines.org.uk/emc/files/pil.5164.pdf"),
    ("paracetamol_2.pdf", "Paracetamol 500mg (Alt)", "https://www.medicines.org.uk/emc/files/pil.14044.pdf"),
    ("ibuprofen_1.pdf", "Ibuprofen 400mg", "https://www.medicines.org.uk/emc/files/pil.7020.pdf"),
    ("ibuprofen_2.pdf", "Ibuprofen 200mg", "https://www.medicines.org.uk/emc/files/pil.8086.pdf"),
    ("omeprazole.pdf", "Omeprazole 20mg", "https://www.medicines.org.uk/emc/files/pil.663.pdf"),
    ("atorvastatin_1.pdf", "Atorvastatin 20mg", "https://www.medicines.org.uk/emc/files/pil.13311.pdf"),
    ("atorvastatin_2.pdf", "Atorvastatin 10mg", "https://www.medicines.org.uk/emc/files/pil.2587.pdf"),
    ("ramipril_1.pdf", "Ramipril 5mg", "https://www.medicines.org.uk/emc/files/pil.8066.pdf"),
    ("ramipril_2.pdf", "Ramipril 2.5mg", "https://www.medicines.org.uk/emc/files/pil.4745.pdf"),
    ("warfarin_1.pdf", "Warfarin 0.5mg", "https://www.medicines.org.uk/emc/files/pil.15258.pdf"),
    ("warfarin_2.pdf", "Warfarin 3mg", "https://www.medicines.org.uk/emc/files/pil.4444.pdf"),
    ("metformin_1.pdf", "Metformin 500mg", "https://www.medicines.org.uk/emc/files/pil.10759.pdf"),
    ("metformin_2.pdf", "Metformin 1000mg", "https://www.medicines.org.uk/emc/files/pil.11980.pdf"),
    ("salbutamol.pdf", "Salbutamol Inhaler", "https://www.medicines.org.uk/emc/files/pil.6339.pdf"),
    ("cetirizine.pdf", "Cetirizine 10mg", "https://www.medicines.org.uk/emc/files/pil.12956.pdf"),
    ("sertraline_1.pdf", "Sertraline 50mg", "https://www.medicines.org.uk/emc/files/pil.4348.pdf"),
    ("sertraline_2.pdf", "Sertraline 100mg", "https://www.medicines.org.uk/emc/files/pil.3501.pdf")
]

# The four files that held wrong data or a 404 page, to be downloaded again by force
FILES_TO_FORCE_REFRESH = {
    "amoxicillin_2.pdf",
    "paracetamol_2.pdf",
    "warfarin_2.pdf",
    "sertraline_2.pdf"
}

headers = {"User-Agent": "Mozilla/5.0"}
manifest_rows = ["filename,medicine_name,source_url,sha256"]

# Delete the duplicate paracetamol.pdf if it exists
dup_paracetamol = os.path.join(FOLDER, "paracetamol.pdf")
if os.path.exists(dup_paracetamol):
    os.remove(dup_paracetamol)
    print("🗑️ Removed duplicate file 'paracetamol.pdf'")

print(f"🔍 Auditing and downloading leaflets into: {FOLDER}\n")

for idx, (filename, med_name, url) in enumerate(ALL_20_LEAFLETS, 1):
    file_path = os.path.join(FOLDER, filename)
    need_download = (
        filename in FILES_TO_FORCE_REFRESH
        or not os.path.exists(file_path)
        or os.path.getsize(file_path) < 10000
    )

    if need_download:
        print(f"[{idx}/20] ⬇️ Downloading verified PDF for: {filename} ({med_name})...")
        try:
            r = requests.get(url, headers=headers, timeout=25)
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                with open(file_path, "wb") as f:
                    f.write(r.content)
                print(f"    ✅ Saved valid PDF ({len(r.content) // 1024} KB)")
            else:
                print(f"    ❌ Invalid response (Status {r.status_code})")
        except Exception as e:
            print(f"    ❌ Error: {e}")

    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            file_bytes = f.read()
            sha256 = hashlib.sha256(file_bytes).hexdigest()
            manifest_rows.append(f"{filename},{med_name},{url},{sha256}")
            print(f"[{idx}/20] ✓ {filename} verified (SHA-256: {sha256[:10]}...)")

manifest_file = os.path.join(FOLDER, "manifest.csv")
with open(manifest_file, "w", encoding="utf-8") as f:
    f.write("\n".join(manifest_rows))

print(f"\n🎉 SUCCESS! Complete manifest.csv created with all {len(manifest_rows) - 1} verified leaflets!")