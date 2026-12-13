"""Paths, models and settings."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
INDEX_DIR = ROOT / "index"
EVAL_DIR = ROOT / "eval"
GATE_FILE = EVAL_DIR / "gate_threshold.json"

# keep downloaded models inside the project
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))

EMBED_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
LLM_MODEL = os.environ.get("UNIRAG_LLM", "qwen2.5:1.5b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")

# (max words, overlap)
CHUNK_SIZES = {"small": (100, 20), "large": (220, 40)}
DEFAULT_CHUNKS = "large"

CANDIDATES = 20   # passages to re-rank
TOP_K = 4         # passages passed to the LLM
RRF_K = 60        # value from the original RRF paper
DEFAULT_THRESHOLD = 0.0


def load_threshold() -> float:
    if GATE_FILE.exists():
        return float(json.loads(GATE_FILE.read_text(encoding="utf-8"))["threshold"])
    return DEFAULT_THRESHOLD
