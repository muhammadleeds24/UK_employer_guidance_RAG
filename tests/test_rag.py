from src.chunking import chunk_document
from src.generate import NOT_FOUND, build_prompt
from src.retrieval import BM25Retriever, LSARetriever, HybridRetriever, search, tokenize

DOC = {"doc_id": "g/s", "guide_title": "Guide", "section": "Section", "url": "https://www.gov.uk/g/s",
       "text": "\n".join(f"Line {i} about statutory sick pay rules and fit notes for workers." for i in range(60))}


def test_chunks_respect_size_and_overlap():
    chunks = chunk_document(DOC, max_words=100, overlap_words=20)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 100 + 20 for c in chunks)
    first_last_line = chunks[0].text.split("\n")[-1]
    assert first_last_line in chunks[1].text  # overlap carried forward


def test_header_only_in_search_text():
    c = chunk_document(DOC, max_words=0, add_header=True)[0]
    assert c.search_text.startswith("Guide - Section") and not c.text.startswith("Guide - Section")


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The employee was dismissed") == ["dismiss"]


def test_retrievers_find_matching_chunk():
    # BM25 needs a few documents: with only 2, every term's IDF is zero
    docs = [DOC, {**DOC, "doc_id": "h/t", "text": "Holiday entitlement is 5.6 weeks of paid leave a year."},
            {**DOC, "doc_id": "p/a", "text": "Register for PAYE with HMRC before the first payday."},
            {**DOC, "doc_id": "r/d", "text": "Redundancy pay depends on age and length of service."},
            {**DOC, "doc_id": "w/t", "text": "Workplaces should be a reasonable temperature."}]
    chunks = [c for d in docs for c in chunk_document(d, max_words=0)]
    for r in (BM25Retriever(chunks), HybridRetriever([BM25Retriever(chunks), LSARetriever(chunks, dims=2)])):
        assert search(r, "how many weeks holiday", top_k=1)[0][0].doc_id == "h/t"


def test_prompt_numbers_sources():
    c = chunk_document(DOC, max_words=0)[0]
    p = build_prompt("What is SSP?", [(c, 1.0)])
    assert "[1] Guide - Section" in p and "Question: What is SSP?" in p
    assert NOT_FOUND.startswith("I couldn't")
