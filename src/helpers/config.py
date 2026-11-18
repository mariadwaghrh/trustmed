# D:\Trustmed\src\helpers\config.py
import os
from dataclasses import dataclass

# المسارات الأساسية لمشروع TrustMed
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DOMAIN_DATA_DIR = os.path.join(BASE_DIR, "data", "medical")
RAW_DATA_DIR = os.path.join(DOMAIN_DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DOMAIN_DATA_DIR, "processed")
VECTOR_DB_DIR = os.path.join(DOMAIN_DATA_DIR, "vector_db")
COLLECTION_NAME = "trustmed_leaflets"

# الرسائل الثابتة المعتمدة في المقترح (Section 1.8 & Section 1.9)
FIXED_ABSTENTION_MESSAGE = (
    "The available evidence is insufficient to provide a reliable answer. "
    "Please consult a qualified healthcare professional."
)
PROTOTYPE_DISCLAIMER = (
    "This research prototype provides information extracted from selected medicine leaflets. "
    "It does not diagnose disease, prescribe treatment, modify medication dosage, "
    "or replace professional medical advice."
)

@dataclass
class Settings:
    # المسارات
    BASE_DIR: str = BASE_DIR
    RAW_DATA_DIR: str = RAW_DATA_DIR
    PROCESSED_DIR: str = PROCESSED_DIR
    VECTOR_DB_DIR: str = VECTOR_DB_DIR
    COLLECTION_NAME: str = COLLECTION_NAME

    # إعدادات قاعدة بيانات PostgreSQL + pgvector في WSL
    DB_NAME: str = "trustmed_db"
    DB_USER: str = "postgres"
    DB_PASSWORD: str = "trustmed123"
    DB_HOST: str = "127.0.0.1"
    DB_PORT: int = 5432
    TABLE_NAME: str = "leaflet_chunks"

    # النماذج المعتمدة (Table 3.4)
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL_NAME: str = "llama3.2:3b"
    # Where Ollama runs. Default: this computer. For development only, a faster Ollama (e.g. a Colab GPU
    # behind an ngrok link) can be used by setting TRUSTMED_OLLAMA_URL; see explanation/colab_ollama.md.
    # Reported results and the demo use the default, so every number comes from one machine (§3.14).
    OLLAMA_URL: str = os.environ.get("TRUSTMED_OLLAMA_URL", "").strip() or "http://localhost:11434"
    NLI_MODEL_NAME: str = "cross-encoder/nli-deberta-v3-base"
    SPACY_MODEL_NAME: str = "en_core_web_sm"

    # إعدادات التقطيع والاسترجاع (§3.4 & §3.8)
    CHUNK_SIZE: int = 200
    CHUNK_OVERLAP: int = 40
    MAX_TOKEN_LIMIT: int = 256
    TOP_K: int = 3

    # عتبات صمام الأمان (Dual-Threshold Guardrails - §3.10)
    TAU_E: float = 0.60
    TAU_C: float = 0.30

    # الرسائل الثابتة
    ABSTENTION_MESSAGE: str = FIXED_ABSTENTION_MESSAGE
    DISCLAIMER: str = PROTOTYPE_DISCLAIMER

# الكائن الموحد المستخدم في كل ملفات المشروع
settings = Settings()

# توافق مع أي استيراد مباشر في باقي الملفات
EMBEDDING_MODEL_NAME = settings.EMBEDDING_MODEL_NAME
OLLAMA_MODEL_NAME = settings.LLM_MODEL_NAME
NLI_MODEL_NAME = settings.NLI_MODEL_NAME
SPACY_MODEL_NAME = settings.SPACY_MODEL_NAME
CHUNK_SIZE = settings.CHUNK_SIZE
CHUNK_OVERLAP = settings.CHUNK_OVERLAP
MAX_TOKEN_LIMIT = settings.MAX_TOKEN_LIMIT
TOP_K = settings.TOP_K
TAU_E = settings.TAU_E
TAU_C = settings.TAU_C