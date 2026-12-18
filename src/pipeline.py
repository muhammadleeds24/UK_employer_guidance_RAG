"""End-to-end RAG pipeline: load (or build) chunks, retrieve, generate."""
from functools import lru_cache

from src.chunking import build_chunks, load_documents, save_chunks
from src.config import CHUNKS_PATH, DOCS_PATH
from src.generate import NOT_FOUND, generate_answer
from src.retrieval import LSARetriever, build_default_retriever, search

CHUNK_SETTINGS = dict(max_words=200, overlap_words=40, add_header=True)  # best setting from notebook 02
MIN_SEMANTIC_SCORE = 0.2  # below this, the question shares almost nothing with the guidance


@lru_cache(maxsize=1)
def get_retriever():
    chunks = build_chunks(load_documents(DOCS_PATH), **CHUNK_SETTINGS)
    save_chunks(chunks, CHUNKS_PATH)
    return build_default_retriever(chunks), LSARetriever(chunks)


def ask(question: str, backend: str = "ollama", model: str | None = None, top_k: int = 5) -> dict:
    retriever, lsa = get_retriever()
    if lsa.scores(question).max() < MIN_SEMANTIC_SCORE:
        return {"answer": NOT_FOUND, "sources": [], "retriever": retriever.name}
    results = search(retriever, question, top_k=top_k)
    answer = generate_answer(question, results, backend=backend, model=model)
    return {"answer": answer, "sources": [c for c, _ in results], "retriever": retriever.name}


if __name__ == "__main__":
    import sys
    out = ask(" ".join(sys.argv[1:]) or "How much statutory sick pay do I pay?", backend="extractive")
    print(out["answer"]); print(); [print(f"[{i}] {c.guide_title} - {c.section}: {c.url}") for i, c in enumerate(out["sources"], 1)]
