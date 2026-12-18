# UK Employer Guidance Assistant (RAG)

A retrieval-augmented generation (RAG) assistant that answers UK employers' questions (sick pay, holidays, minimum wage, parental leave, dismissal, redundancy and more) **using only official GOV.UK guidance**, with a citation for every answer.

![App](reports/app/app_answer.png)

## Why

Small employers have to follow dozens of GOV.UK guides. A general chatbot can make up rules or quote out-of-date figures. This assistant retrieves the relevant official passages first, tells the LLM to answer **only** from them, and shows the sources so every claim can be checked.

## Data

- **26 employer-facing GOV.UK guides** → **129 sections**, about **33,000 words**, downloaded from the official [GOV.UK Content API](https://content-api.publishing.service.gov.uk/)
- Split into **246 chunks** of about 200 words with 40-word overlap
- Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)

## How it works

```
Question ──► Hybrid retrieval ──► top 5 GOV.UK passages ──► LLM (Ollama or Claude) ──► answer + [n] citations
               BM25 keywords        (one per section)          "answer only from the sources,
               + LSA / embeddings                               say if they don't cover it"
               fused with RRF
```

1. **Ingestion:** GOV.UK Content API → HTML to clean text, one document per guide section (`src/ingest.py`)
2. **Chunking:** whole-line packing to ~200 words, 40-word overlap, plus a "Guide – Section" header used only for search (`src/chunking.py`)
3. **Retrieval:** BM25 + LSA (TF-IDF + SVD) combined with Reciprocal Rank Fusion. Uses `sentence-transformers` embeddings instead of LSA when installed (`src/retrieval.py`)
4. **Generation:** grounded prompt with numbered sources. Backends: **Ollama** (local, free), **Claude** (API) or a no-LLM extractive mode (`src/generate.py`)
5. **App:** Streamlit chat with sources and links (`app/streamlit_app.py`)

## Results: retrieval evaluation

44 realistic employer questions, each labelled with the GOV.UK section(s) that answer it (`eval/questions.jsonl`).

| Step | hit@1 | hit@3 | hit@5 | MRR@10 |
|---|---|---|---|---|
| 1. Baseline: BM25 on whole sections | 0.545 | 0.909 | 0.932 | 0.761 |
| 2. + title header on each chunk | 0.614 | 0.932 | 0.932 | 0.806 |
| 3. + 200-word chunks with overlap | 0.659 | 0.932 | 0.955 | 0.834 |
| **4. + hybrid BM25 + LSA (final)** | **0.773** | **0.955** | **0.955** | **0.901** |

**Retrieval improved from 55% to 77% top-1 accuracy (MRR 0.76 → 0.90), and the right section is in the top 5 for 95% of questions.**

![Improvement](reports/figures/03_improvement_steps.png)

**Error analysis and limits (see `notebooks/02_retrieval_evaluation.ipynb`):**
- Most remaining misses rank the correct section 2nd. With 5 sources sent to the LLM, the answer is still available.
- Vocabulary gaps ("get back" vs "recover") defeat word-based retrieval; neural embeddings or LLM query rewriting would fix these.
- 44 questions is a small test set, and settings were chosen on the same set, so treat ±0.03 as noise.
- Similarity scores can't reliably spot out-of-scope questions (a VAT question looks like an HR one), so refusals rely on the LLM instruction. They are measured by `eval/evaluate_answers.py`.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate                    # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python -m src.ingest                      # optional: re-download the latest GOV.UK guidance
ollama pull llama3.2                      # local LLM (or set ANTHROPIC_API_KEY to use Claude)
streamlit run app/streamlit_app.py

python -m pytest -q                                          # unit tests
python -m eval.evaluate_answers --backend ollama --model llama3.2   # answer-quality check
```

## Project structure

```
├── app/streamlit_app.py        # chat UI with sources
├── data/processed/             # documents.jsonl (cleaned GOV.UK sections), chunks.jsonl
├── eval/
│   ├── questions.jsonl         # 44 labelled questions
│   ├── out_of_scope.jsonl      # questions the assistant should decline
│   └── evaluate_answers.py     # end-to-end answer checks
├── notebooks/
│   ├── 01_ingestion_and_chunking.ipynb
│   └── 02_retrieval_evaluation.ipynb
├── reports/                    # figures and app screenshot
├── src/
│   ├── config.py  ingest.py  chunking.py  retrieval.py
│   ├── evaluate.py  generate.py  pipeline.py
└── tests/test_rag.py
```

## Tools

Python · GOV.UK Content API · BeautifulSoup · rank-bm25 · scikit-learn (TF-IDF, SVD) · sentence-transformers (optional) · Ollama · Anthropic Claude API · Streamlit · pytest

*General guidance only, not legal advice.*
