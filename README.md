# UK Employer Guidance Assistant (RAG)

A retrieval-augmented generation (RAG) assistant that answers UK employers' questions using only official GOV.UK guidance, with citations.

## Plan

| Week | Branch | Scope |
|---|---|---|
| 1 | `week-1-ingestion` | Download GOV.UK guides via the Content API, clean, chunk |
| 2 | `week-2-retrieval` | BM25, LSA and hybrid retrieval, labelled question set |
| 3 | `week-3-evaluation` | Retrieval experiments, error analysis |
| 4 | `week-4-app` | Answer generation (Ollama / Claude), Streamlit chat app, tests |

Each week is developed on its own branch and merged into `main` through a pull request.
