# UK Employer Guidance Assistant (RAG)

A retrieval-augmented generation (RAG) assistant that answers UK employers' questions using only official GOV.UK guidance, with citations.

**Status:** Weeks 1-3 complete.

| Step | hit@1 | hit@5 | MRR@10 |
|---|---|---|---|
| Baseline: BM25 on whole sections | 0.545 | 0.932 | 0.761 |
| Final: hybrid BM25 + LSA, 200-word chunks + header | 0.773 | 0.955 | 0.901 |

See `notebooks/02_retrieval_evaluation.ipynb` for the full grid and error analysis.

Contains public sector information licensed under the Open Government Licence v3.0.
