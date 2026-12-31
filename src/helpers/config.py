# D:\Trustmed\src\helpers\config.py
import os
from dataclasses import dataclass

# Main paths of the TrustMed project
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DOMAIN_DATA_DIR = os.path.join(BASE_DIR, "data", "medical")
RAW_DATA_DIR = os.path.join(DOMAIN_DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DOMAIN_DATA_DIR, "processed")
VECTOR_DB_DIR = os.path.join(DOMAIN_DATA_DIR, "vector_db")
COLLECTION_NAME = "trustmed_leaflets"


def local_setting(name: str, default: str = "") -> str:
    """A setting of this computer only (for example the database password): read from the environment, or else from
    the file .env at the root of the project, which is never uploaded (see .gitignore and the README)."""
    if os.environ.get(name):
        return os.environ[name]
    path = os.path.join(BASE_DIR, ".env")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                key, sep, value = line.strip().partition("=")
                if sep and key.strip() == name:
                    return value.strip()
    return default

# Fixed messages from the proposal (Section 1.8 & Section 1.9)
FIXED_ABSTENTION_MESSAGE = (
    "The available evidence is insufficient to provide a reliable answer. "
    "Please consult a qualified healthcare professional."
)
PROTOTYPE_DISCLAIMER = (
    "This research prototype provides information extracted from selected medicine leaflets. "
    "It does not diagnose disease, prescribe treatment, modify medication dosage, "
    "or replace professional medical advice."
)

# Plain-language title for each leaflet section, used by the "titled" embedding.
SECTION_TITLES = {
    "Section 1": "Uses and Indications",
    "Section 2": "Warnings, Precautions and Contraindications",
    "Section 3": "Dosage and Administration",
    "Section 4": "Side Effects",
    "Section 5": "Storage Instructions",
    "Section 6": "Ingredients and Package Contents",
    "Instructions for use": "Instructions for Use",
    "Front page": "Patient Information Leaflet",
}


def titled_text(chunk: dict) -> str:
    """The text the "titled" embedding is made from: e.g. "Paracetamol - Dosage and Administration\\n<chunk>"."""
    return f"{chunk['medicine']} - {SECTION_TITLES[chunk['section']]}\n{chunk['content']}"


@dataclass
class Settings:
    # Paths
    BASE_DIR: str = BASE_DIR
    RAW_DATA_DIR: str = RAW_DATA_DIR
    PROCESSED_DIR: str = PROCESSED_DIR
    VECTOR_DB_DIR: str = VECTOR_DB_DIR
    COLLECTION_NAME: str = COLLECTION_NAME

    # PostgreSQL + pgvector database settings (in WSL)
    DB_NAME: str = "trustmed_db"
    DB_USER: str = "postgres"
    DB_PASSWORD: str = local_setting("TRUSTMED_DB_PASSWORD")   # kept in .env, never in the code
    DB_HOST: str = "127.0.0.1"
    DB_PORT: int = 5432
    TABLE_NAME: str = "leaflet_chunks"

    # The chosen models (Table 3.4)
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL_NAME: str = "llama3.2:3b"
    # Where Ollama runs. Default: this computer. For development only, a faster Ollama (e.g. a Colab GPU
    # behind an ngrok link) can be used by setting TRUSTMED_OLLAMA_URL; see explanation/colab_ollama.md.
    # Reported results and the demo use the default, so every number comes from one machine (§3.14).
    OLLAMA_URL: str = os.environ.get("TRUSTMED_OLLAMA_URL", "").strip() or "http://localhost:11434"
    NLI_MODEL_NAME: str = "cross-encoder/nli-deberta-v3-base"
    SPACY_MODEL_NAME: str = "en_core_web_sm"

    # Chunking and retrieval settings (§3.4 & §3.8)
    CHUNK_SIZE: int = 200
    CHUNK_OVERLAP: int = 40
    MAX_TOKEN_LIMIT: int = 256
    TOP_K: int = 5   # chosen on the Benchmark B development questions (decisions.json, 21/12/2026); was 3 before

    # Guardrail settings (Dual-Threshold Guardrails - §3.10), chosen on the Benchmark A dev split (30/12/2026,
    # data/benchmarks/benchmark_a/results/selection.json); aggregation and evidence unit chosen on the Benchmark B
    # dev answers (data/benchmarks/benchmark_b/results/guard_choice.json). Before: 0.60 / 0.30 with no temperature.
    TAU_E: float = 0.15
    TAU_C: float = 0.70
    NLI_TEMPERATURE: float = 3.5817255158395422
    NLI_AGGREGATION: str = "max"

    # Which chunk embedding search uses: "original" (the chunk text, as in the proposal) or "titled"
    # (medicine name and section title above the chunk text; Hala's title enrichment, Nov 2026).
    # Only search uses the title: Llama and the guardrail always read the original chunk text.
    # The final choice is made on the Benchmark B dev split (§3.12), not on the 20 pilot questions.
    EMBEDDING_VARIANT: str = "original"

    # Fixed messages
    ABSTENTION_MESSAGE: str = FIXED_ABSTENTION_MESSAGE
    DISCLAIMER: str = PROTOTYPE_DISCLAIMER

# The single settings object used by every project file
settings = Settings()

# Keeps direct imports in the other files working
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
NLI_TEMPERATURE = settings.NLI_TEMPERATURE
NLI_AGGREGATION = settings.NLI_AGGREGATION