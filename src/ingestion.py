import sys
import os
import re
import json
import pymupdf
from transformers import AutoTokenizer
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

# reading paths
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from helpers.config import (
        RAW_DATA_DIR, PROCESSED_DIR, VECTOR_DB_DIR, COLLECTION_NAME,
        EMBEDDING_MODEL_NAME, CHUNK_SIZE, CHUNK_OVERLAP, MAX_TOKEN_LIMIT
    )
except ImportError:
    from src.helpers.config import (
        RAW_DATA_DIR, PROCESSED_DIR, VECTOR_DB_DIR, COLLECTION_NAME,
        EMBEDDING_MODEL_NAME, CHUNK_SIZE, CHUNK_OVERLAP, MAX_TOKEN_LIMIT
    )

# Loading Tokenizer & Embedding Model
print(f"🚀 Loading Tokenizer & Embedding Model ({EMBEDDING_MODEL_NAME})...")
tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    model_kwargs={"device": "cpu"}
)

# الأنماط القياسية الشاملة للأقسام الستة في النشرات الطبية (MHRA / emc)
SECTION_PATTERNS = [
    (1, r"(?:^|\b)(?:1[\.\s]+)?what\s+.*?\s+(?:is|are)\s+(?:and\s+what\s+(?:it|they)\s+(?:is|are)\s+used\s*(?:for)?|for)\b"),
    (2, r"(?:^|\b)(?:2[\.\s]+)?(?:what\s+you\s+need\s+to\s+know\s+before\s+(?:you\s+)?(?:take|use|taking|using)|before\s+(?:you\s+)?(?:take|use|taking|using)\s+(?:this|the)\s+medicine)\b"),
    (3, r"(?:^|\b)(?:3[\.\s]+)?how\s+to\s+(?:take|use)\b"),
    (4, r"(?:^|\b)(?:4[\.\s]+)?possible\s+side[\s\-]*effects\b"),
    (5, r"(?:^|\b)(?:5[\.\s]+)?(?:how\s+to\s+store|storing\s+(?:this|the)\s+medicine)\b"),
    (6, r"(?:^|\b)(?:6[\.\s]+)?(?:contents\s+of\s+the\s+pack|further\s+information)\b")
]


# ==========================================
# أ) الخطوة الأولى: استخراج النص المرتب حسب الأعمدة والفقرات (Layout-Aware Extraction)
# ==========================================
def extract_ordered_blocks(pdf_path: str):
    """
    يستخرج الفقرات النصية مع الحفاظ على ترتيب القراءة الصحيح للنشرات ذات العمودين
    (كما هو محدد في القسم 3.4 من مقترح المشروع) مع الاحتفاظ بفواصل الأسطر لتحديد الأقسام بدقة.
    """
    doc = pymupdf.open(pdf_path)
    ordered_blocks = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        page_width = page.rect.width
        mid_x = page.rect.width / 2.0

        raw_blocks = page.get_text("blocks")
        text_blocks = []

        for b in raw_blocks:
            # b = (x0, y0, x1, y1, "text", block_no, block_type)
            if len(b) < 7 or b[6] != 0:  # تجاهل الصور والعناصر غير النصية
                continue
            x0, y0, x1, y1, raw_text = b[0], b[1], b[2], b[3], b[4]

            clean_lines = []
            for line in raw_text.split("\n"):
                line_str = re.sub(r"\s+", " ", line.strip())
                if len(line_str) > 2 and "pharmacode" not in line_str.lower():
                    clean_lines.append(line_str)

            # الاحتفاظ بفاصل السطر \n حتى يتم تقسيم الأسطر بدقة قبل اكتشاف عناوين الأقسام
            block_text = "\n".join(clean_lines).strip()
            if len(block_text) > 3:
                text_blocks.append((x0, y0, x1, y1, block_text))

        # تحديد ما إذا كانت الصفحة مقسمة إلى عمودين
        left_col = [b for b in text_blocks if b[2] <= mid_x + 25]
        right_col = [b for b in text_blocks if b[0] >= mid_x - 25]

        if len(left_col) >= 2 and len(right_col) >= 2:
            # ترتيب الفقرات التي تمتد بعرض الصفحة أولاً ثم العمود الأيسر ثم الأيمن
            spanning = [b for b in text_blocks if b not in left_col and b not in right_col]
            spanning.sort(key=lambda item: item[1])
            left_col.sort(key=lambda item: item[1])
            right_col.sort(key=lambda item: item[1])
            sorted_page_blocks = spanning + left_col + right_col
        else:
            sorted_page_blocks = sorted(text_blocks, key=lambda item: (round(item[1] / 10), item[0]))

        for _, _, _, _, raw_text in sorted_page_blocks:
            for line in raw_text.split("\n"):
                line_str = re.sub(r"\s+", " ", line.strip())
                if len(line_str) > 2 and "pharmacode" not in line_str.lower():
                    ordered_blocks.append({
                        "page": page_num + 1,
                        "text": line_str
                    })
    return ordered_blocks


# ==========================================
# ب) الخطوة الثانية: تحديد الأقسام الستة بدقة (بما في ذلك العناوين المدمجة داخل الفقرات)
# ==========================================
def split_blocks_into_sections(blocks_data):
    """
    يقسم الفقرات المرتبة إلى المقاطع التابعة لكل قسم من الأقسام الستة (Section 1 .. Section 6)
    مع استبعاد فهرس المحتويات (In this leaflet) والإحالات المرجعية مثل (see section 4).
    """
    sections_dict = {}
    current_section = "Section 1"

    for item in blocks_data:
        page = item["page"]
        text = item["text"].strip()
        if not text:
            continue

        lower = text.lower()

        # تجاهل تغيير القسم داخل سطر فهرس المحتويات (What is in this leaflet / In this leaflet)
        if "in this leaflet" in lower or "what is in this leaflet" in lower:
            sec1_matches = list(re.finditer(SECTION_PATTERNS[0][1], lower))
            if len(sec1_matches) >= 2:
                cut = sec1_matches[1].start()
                sections_dict.setdefault(current_section, []).append({"page": page, "text": text[:cut].strip()})
                text = text[cut:].strip()
                lower = text.lower()
            else:
                sections_dict.setdefault(current_section, []).append({"page": page, "text": text})
                continue

        # البحث عن أي عنوان قسم حقيقي داخل النص
        heading_hits = []
        for sec_num, pat in SECTION_PATTERNS:
            for m in re.finditer(pat, lower):
                start_pos = m.start()
                prefix = lower[max(0, start_pos - 35):start_pos]
                if re.search(r"(?:see|in|under|refer to|listed in|any|other|report|get)\s+(?:also\s+)?(?:section\s*[1-6]?\s*[:\-]?\s*)?$", prefix):
                    continue
                matched_str = lower[m.start():m.end()]
                if not re.match(r"^[1-6][\.\s]", matched_str):
                    if re.search(r"(?:shown|told|know|instructions\s+on|questions\s+on|advice\s+on|remember|forget)\s+$", prefix):
                        continue
                heading_hits.append((start_pos, f"Section {sec_num}"))

        if not heading_hits:
            sections_dict.setdefault(current_section, []).append({"page": page, "text": text})
        else:
            heading_hits.sort(key=lambda x: x[0])
            last_idx = 0
            for pos, new_sec in heading_hits:
                if pos > last_idx:
                    prev_txt = text[last_idx:pos].strip()
                    if prev_txt:
                        sections_dict.setdefault(current_section, []).append({"page": page, "text": prev_txt})
                current_section = new_sec
                last_idx = pos
            rem_txt = text[last_idx:].strip()
            if rem_txt:
                sections_dict.setdefault(current_section, []).append({"page": page, "text": rem_txt})

    return sections_dict


def chunk_section_text_cleanly(section_text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """
    يقسم النص إلى مقاطع (200 توكن مع تداخل 40 توكن) باستخدام مواقع الأحرف الأصلية (offset_mapping)
    للحفاظ على النص الأصلي (بدون أحرف ## المقطوعة أو تحويل النص إلى حروف صغيرة).
    """
    encoded = tokenizer(
        section_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False
    )
    input_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    if not input_ids:
        return []

    stride = chunk_size - overlap
    chunks_out = []

    for i in range(0, len(input_ids), stride):
        end_idx = min(i + chunk_size, len(input_ids))
        start_char = offsets[i][0]
        end_char = offsets[end_idx - 1][1]

        # توسيع بداية ونهاية المقطع لتجنب قطع الكلمة من المنتصف
        while start_char > 0 and not section_text[start_char - 1].isspace():
            start_char -= 1
        while end_char < len(section_text) and not section_text[end_char].isspace():
            end_char += 1

        chunk_str = section_text[start_char:end_char].strip()
        actual_tokens = tokenizer.encode(chunk_str, add_special_tokens=False, truncation=False)

        # ضمان عدم تجاوز الحد الأقصى للنموذج (256 توكن)
        if len(actual_tokens) > MAX_TOKEN_LIMIT:
            capped_end_char = offsets[min(i + MAX_TOKEN_LIMIT - 2, len(offsets) - 1)][1]
            chunk_str = section_text[start_char:capped_end_char].strip()
            actual_tokens = tokenizer.encode(chunk_str, add_special_tokens=False, truncation=False)

        if len(actual_tokens) >= 15 or len(chunks_out) == 0:
            chunks_out.append((chunk_str, len(actual_tokens)))

        if i + chunk_size >= len(input_ids):
            break

    return chunks_out


def chunk_document(blocks_data, medicine_name: str, filename: str):
    sections_dict = split_blocks_into_sections(blocks_data)

    chunks = []
    for sec_name in sorted(sections_dict.keys()):
        items = sections_dict[sec_name]
        full_sec_text = " ".join([it["text"] for it in items])
        base_page = items[0]["page"] if items else 1

        sec_chunks = chunk_section_text_cleanly(full_sec_text, CHUNK_SIZE, CHUNK_OVERLAP)
        for chunk_text, tok_count in sec_chunks:
            chunks.append({
                "medicine": medicine_name,
                "filename": filename,
                "section": sec_name,
                "page": base_page,
                "token_count": tok_count,
                "content": chunk_text
            })

    return chunks


# ==========================================
# ج) الخطوة الثالثة: التضمين والتخزين (Embedding & Indexing)
# ==========================================
def resolve_raw_data_dir():
    """يتحقق من مسار ملفات الـ PDF سواء في data/medical/raw أو data/raw_leaflets."""
    if os.path.exists(RAW_DATA_DIR) and any(f.lower().endswith(".pdf") for f in os.listdir(RAW_DATA_DIR)):
        return RAW_DATA_DIR
    fallback_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "raw_leaflets"))
    if os.path.exists(fallback_dir):
        return fallback_dir
    return RAW_DATA_DIR


def run_full_ingestion():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(VECTOR_DB_DIR, exist_ok=True)

    active_raw_dir = resolve_raw_data_dir()
    pdf_files = sorted([f for f in os.listdir(active_raw_dir) if f.lower().endswith(".pdf")])

    # استبعاد الملفات المكررة غير المرقمة إذا كانت النسخة المرقمة موجودة
    lower_map = {f.lower(): f for f in pdf_files}
    for dup_base in ["paracetamol.pdf", "amoxicillin.pdf"]:
        numbered_1 = dup_base.replace(".pdf", "_1.pdf")
        if dup_base in lower_map and numbered_1 in lower_map:
            actual_name = lower_map[dup_base]
            print(f"ℹ️ Skipping duplicate '{actual_name}' because '{lower_map[numbered_1]}' is present.")
            pdf_files.remove(actual_name)

    print(f"\n📂 Found {len(pdf_files)} PDF files in {active_raw_dir}\n")

    all_chunks_json = []
    langchain_docs = []

    for idx, filename in enumerate(pdf_files, 1):
        pdf_path = os.path.join(active_raw_dir, filename)
        medicine_name = filename.replace(".pdf", "").replace("_", " ").title()

        # 1. استخراج الفقرات المرتبة
        blocks = extract_ordered_blocks(pdf_path)
        # 2. تحديد الأقسام الستة وتقطيع النص
        file_chunks = chunk_document(blocks, medicine_name, filename)
        all_chunks_json.extend(file_chunks)

        detected_secs = sorted(list({ch["section"] for ch in file_chunks}))

        for ch in file_chunks:
            langchain_docs.append(
                Document(
                    page_content=ch["content"],
                    metadata={
                        "medicine": ch["medicine"],
                        "filename": ch["filename"],
                        "section": ch["section"],
                        "page": ch["page"],
                        "token_count": ch["token_count"]
                    }
                )
            )
        print(f"  [{idx}/{len(pdf_files)}] ✓ {filename}: {len(file_chunks)} chunks | Sections: {detected_secs}")

    # حفظ المقاطع كملف JSON للمعاينة والتوثيق ولإدخالها في PostgreSQL
    json_path = os.path.join(PROCESSED_DIR, f"{COLLECTION_NAME}_chunks.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks_json, f, indent=2, ensure_ascii=False)
    print(f"\n📄 Saved {len(all_chunks_json)} clean chunks metadata to: {json_path}")
    print(f"🎉 INGESTION COMPLETE! Total indexed chunks: {len(langchain_docs)}")


if __name__ == "__main__":
    run_full_ingestion()