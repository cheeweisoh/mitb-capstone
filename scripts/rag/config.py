from pathlib import Path

# Every dataset path below is written relative to the repo root, which only
# resolves when the process happens to be launched from there. Anchor them once
# so importing these modules works from any cwd -- including scripts/rag itself.
ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset"
ENV_PATH = ROOT / ".env"

# CHUNKS_PATH = DATASET / "rag/rag_chunks_tighter.csv"
CHUNKS_PATH = DATASET / "rag/rag_chunks_v2.csv"
# INDEX_DIR = DATASET / "rag/llamaindex_faiss_tighter"
INDEX_DIR = DATASET / "rag/llamaindex_faiss_v2"
QA_PATH = DATASET / "guidelines/guidelines_qa_pairs.csv"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 10
MAX_CONTEXT_CHARS = 10000
MIN_SCORE = 0.4
DEVICE = None
