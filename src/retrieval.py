"""Retrievers: BM25 (keywords), LSA (TF-IDF + SVD), optional dense embeddings, and a hybrid (RRF)."""
import re

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.chunking import Chunk

STOPWORDS = set("""a an and are as at be been but by can could do does for from has have how i if in into is it its
me my of on or our so than that the their them then there these they this to was we were what when where which who
why will with would you your yours employee employees employer employers staff someone""".split())


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9£]+", text.lower())
    return [_stem(t) for t in toks if t not in STOPWORDS]


def _stem(t: str) -> str:
    """Very light suffix stripping so 'dismissed'/'dismissal'/'dismiss' match."""
    for suf in ("ations", "ation", "ments", "ment", "ness", "ings", "ing", "ies", "ied", "als", "al", "ed", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


class BM25Retriever:
    name = "BM25"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.search_text) for c in chunks])

    def scores(self, query: str) -> np.ndarray:
        return self.bm25.get_scores(tokenize(query))


class LSARetriever:
    """Latent Semantic Analysis: TF-IDF reduced with SVD, so related words share dimensions."""
    name = "LSA"

    def __init__(self, chunks: list[Chunk], dims: int = 150):
        self.chunks = chunks
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, ngram_range=(1, 2), sublinear_tf=True, min_df=1, token_pattern=None)
        X = self.vec.fit_transform([c.search_text for c in chunks])
        self.svd = TruncatedSVD(n_components=min(dims, X.shape[1] - 1, X.shape[0] - 1), random_state=42)
        self.emb = normalize(self.svd.fit_transform(X))

    def scores(self, query: str) -> np.ndarray:
        q = normalize(self.svd.transform(self.vec.transform([query])))
        return self.emb @ q[0]


class DenseRetriever:
    """Sentence-transformer embeddings. Used automatically when the package and model are available."""
    name = "Dense"

    def __init__(self, chunks: list[Chunk], model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.emb = self.model.encode([c.search_text for c in chunks], normalize_embeddings=True, show_progress_bar=False)

    def scores(self, query: str) -> np.ndarray:
        return self.emb @ self.model.encode([query], normalize_embeddings=True)[0]


class HybridRetriever:
    """Reciprocal Rank Fusion: combine rankings, not raw scores (which are on different scales)."""

    def __init__(self, retrievers: list, k: int = 60):
        self.retrievers, self.k = retrievers, k
        self.chunks = retrievers[0].chunks
        self.name = "Hybrid (" + " + ".join(r.name for r in retrievers) + ")"

    def scores(self, query: str) -> np.ndarray:
        fused = np.zeros(len(self.chunks))
        for r in self.retrievers:
            ranks = np.argsort(np.argsort(-r.scores(query)))
            fused += 1.0 / (self.k + ranks + 1)
        return fused


def search(retriever, query: str, top_k: int = 5, one_per_section: bool = True) -> list[tuple[Chunk, float]]:
    """Top chunks for a query. one_per_section avoids returning near-duplicate overlapping chunks."""
    s = retriever.scores(query)
    out, seen = [], set()
    for i in np.argsort(-s):
        c = retriever.chunks[i]
        if one_per_section and c.doc_id in seen:
            continue
        seen.add(c.doc_id)
        out.append((c, float(s[i])))
        if len(out) == top_k:
            break
    return out


def build_default_retriever(chunks: list[Chunk]):
    """Hybrid BM25 + dense embeddings if available, otherwise BM25 + LSA."""
    try:
        dense = DenseRetriever(chunks)
        return HybridRetriever([BM25Retriever(chunks), dense])
    except Exception:
        return HybridRetriever([BM25Retriever(chunks), LSARetriever(chunks)])
