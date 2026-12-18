# UK Employer Guidance Assistant (RAG)

A retrieval-augmented generation (RAG) assistant that answers UK employers' questions using only official GOV.UK guidance, with citations.

**Status:** Week 1 complete. 26 GOV.UK employer guides, 129 sections (~33,000 words), 246 chunks.

```bash
pip install -r requirements.txt
python -m src.ingest      # download and clean GOV.UK guidance
python -m src.chunking    # build chunks
```

Contains public sector information licensed under the Open Government Licence v3.0.
