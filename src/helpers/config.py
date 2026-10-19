# D:\Trustmed\src\helpers\config.py
import os
from dataclasses import dataclass

# المسارات الأساسية لمشروع TrustMed
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DOMAIN_DATA_DIR = os.path.join(BASE_DIR, "data", "medical")
RAW_DATA_DIR = os.path.join(DOMAIN_DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DOMAIN_DATA_DIR, "processed")

@dataclass
class Settings:
    # المسارات
    BASE_DIR: str = BASE_DIR
    RAW_DATA_DIR: str = RAW_DATA_DIR
    PROCESSED_DIR: str = PROCESSED_DIR

    # إعدادات قاعدة بيانات PostgreSQL + pgvector في WSL
    DB_NAME: str = "trustmed_db"
    DB_USER: str = "postgres"
    DB_PASSWORD: str = "trustmed123"
    DB_HOST: str = "127.0.0.1"
    DB_PORT: int = 5432
    TABLE_NAME: str = "leaflet_chunks"

    # النماذج المعتمدة
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL_NAME: str = "llama3.2:3b"
    NLI_MODEL_NAME: str = "cross-encoder/nli-deberta-v3-base"

    # إعدادات التقطيع والاسترجاع
    CHUNK_SIZE: int = 200
    CHUNK_OVERLAP: int = 40
    MAX_TOKEN_LIMIT: int = 256
    TOP_K: int = 3

    # عتبات صمام الأمان (Dual-Threshold Guardrails)
    TAU_E: float = 0.60
    TAU_C: float = 0.30

# الكائن الموحد المستخدم في كل ملفات المشروع
settings = Settings()

# توافق مع أي استيراد قديم مباشر
EMBEDDING_MODEL_NAME = settings.EMBEDDING_MODEL_NAME
OLLAMA_MODEL_NAME = settings.LLM_MODEL_NAME
NLI_MODEL_NAME = settings.NLI_MODEL_NAME
TOP_K = settings.TOP_K
TAU_E = settings.TAU_E
TAU_C = settings.TAU_C