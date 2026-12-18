"""Split guide sections into overlapping chunks for retrieval."""
import json
import re
from dataclasses import dataclass, asdict

from src.config import CHUNKS_PATH, DOCS_PATH


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    guide_title: str
    section: str
    url: str
    text: str          # the passage shown to the LLM and the user
    search_text: str   # what the retriever indexes (optionally with a title header)


def load_documents(path=DOCS_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _split_units(text: str) -> list[str]:
    """Paragraph/line units; long lines are split into sentences."""
    units = []
    for line in [l.strip() for l in text.split("\n") if l.strip()]:
        if len(line.split()) > 120:
            units.extend(s for s in re.split(r"(?<=[.!?])\s+", line) if s)
        else:
            units.append(line)
    return units


def chunk_document(doc: dict, max_words: int = 200, overlap_words: int = 40, add_header: bool = True) -> list[Chunk]:
    """Greedy packing of whole lines into ~max_words chunks, carrying ~overlap_words of context forward.

    max_words=0 keeps each guide section as one chunk.
    """
    header = f"{doc['guide_title']} - {doc['section']}"
    units = _split_units(doc["text"])
    if max_words <= 0:
        groups = [units]
    else:
        groups, cur = [], []
        for u in units:
            if cur and sum(len(x.split()) for x in cur) + len(u.split()) > max_words:
                groups.append(cur)
                # carry the last lines (up to overlap_words) into the next chunk
                carry, n = [], 0
                for x in reversed(cur):
                    if n + len(x.split()) > overlap_words:
                        break
                    carry.insert(0, x); n += len(x.split())
                cur = carry
            cur.append(u)
        if cur:
            groups.append(cur)
    chunks = []
    for i, g in enumerate(groups):
        body = "\n".join(g).replace("## ", "")
        chunks.append(Chunk(
            chunk_id=f"{doc['doc_id']}#{i}", doc_id=doc["doc_id"], guide_title=doc["guide_title"],
            section=doc["section"], url=doc["url"], text=body,
            search_text=f"{header}\n{body}" if add_header else body))
    return chunks


def build_chunks(docs: list[dict], **kw) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, **kw)]


def save_chunks(chunks: list[Chunk], path=CHUNKS_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path=CHUNKS_PATH) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


if __name__ == "__main__":
    chunks = build_chunks(load_documents())
    save_chunks(chunks)
    print(f"Saved {len(chunks)} chunks to {CHUNKS_PATH}")
