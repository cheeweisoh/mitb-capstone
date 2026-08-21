from functools import lru_cache
from pathlib import Path

# Import order, not a stray import: faiss-cpu and torch each bundle their own
# libomp on macOS, and whichever loads first wins. If faiss wins, loading a torch
# model afterwards segfaults (SIGSEGV, no traceback) -- which is every local
# arm, since indexing is the first thing run_rag imports. Keep torch above faiss.
import torch  # noqa: F401
import faiss
import pandas as pd
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore

from config import CHUNKS_PATH, DEVICE, EMBED_MODEL, INDEX_DIR, MIN_SCORE, TOP_K

META_KEYS = ["source_file", "start_page", "end_page", "heading", "chunk_index", "word_count"]

def load_chunks(path: Path = CHUNKS_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"chunk_id", "text", *META_KEYS} - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    return df

# def row_to_node(row, embed_heading: bool = True) -> TextNode:
#     meta = {k: row[k] for k in META_KEYS}
#     text = f"{row.source_file.removesuffix('.pdf')}. {row.heading}. {row.text}" if embed_heading else row["text"]
#     node = TextNode(id_=row["chunk_id"], text=text, metadata=meta)
#     node.text_template = "{content}"
#     node.excluded_embed_metadata_keys = list(meta)
#     node.excluded_llm_metadata_keys = list(meta)
#     node.metadata["raw_text"] = row["text"]   # what the generator should see, unprefixed
#     return node

def row_to_node(row) -> TextNode:
    meta = {k: row[k] for k in META_KEYS}
    node = TextNode(id_=row["chunk_id"], text=row["text"], metadata=meta)
    node.text_template = "{content}"
    node.excluded_embed_metadata_keys = list(meta)
    node.excluded_llm_metadata_keys = list(meta)
    return node


def load_nodes(path: Path = CHUNKS_PATH, verbose: bool = True) -> list[TextNode]:
    chunks_df = load_chunks(path)
    nodes = [row_to_node(r) for _, r in chunks_df.iterrows()]
    if verbose:
        print(len(nodes), "chunks |", chunks_df.source_file.nunique(), "documents")
    return nodes


embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL, device=DEVICE, normalize=True)

def get_index(nodes=None, index_dir: Path = INDEX_DIR, rebuild: bool = False) -> VectorStoreIndex:
    if not rebuild and (index_dir / "docstore.json").exists():
        vs = FaissVectorStore.from_persist_dir(str(index_dir))
        ctx = StorageContext.from_defaults(vector_store=vs, persist_dir=str(index_dir))
        return load_index_from_storage(ctx, embed_model=embed_model)

    dim = len(embed_model.get_text_embedding("dimension probe"))
    vs = FaissVectorStore(faiss_index=faiss.IndexFlatIP(dim))  # IP + normalized = cosine
    ctx = StorageContext.from_defaults(vector_store=vs)
    index = VectorStoreIndex(nodes, storage_context=ctx, embed_model=embed_model)
    index_dir.mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=str(index_dir))
    return index


@lru_cache(maxsize=1)
def default_index() -> VectorStoreIndex:
    """The index every caller shares when none is passed in. Cached because
    search_embedding resolves it per call and get_index() re-reads FAISS + the
    docstore off disk each time."""
    return get_index()


COLS = ["chunk_id", "source_file", "start_page", "end_page", "heading",
        "score", "rank", "word_count", "text"]

def search_embedding(emb: list[float], top_k: int = TOP_K,
                     min_score: float = MIN_SCORE,
                     index: VectorStoreIndex | None = None) -> pd.DataFrame:
    index = index if index is not None else default_index()
    res = index.vector_store.query(VectorStoreQuery(query_embedding=emb, similarity_top_k=top_k))
    pos_to_id = index.index_struct.nodes_dict
    rows = []
    for rank, (pos, sim) in enumerate(zip(res.ids, res.similarities), start=1):
        node = index.docstore.get_node(pos_to_id[pos])
        rows.append({**node.metadata, "chunk_id": node.node_id, "text": node.text,
                     "score": float(sim), "rank": rank})
    df = pd.DataFrame(rows, columns=COLS)
    return df[df.score >= min_score].reset_index(drop=True)
