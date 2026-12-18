"""Retrieval evaluation: hit rate@k and MRR against the labelled question set."""
import json

import pandas as pd

from src.config import ROOT
from src.retrieval import search

QUESTIONS_PATH = ROOT / "eval" / "questions.jsonl"


def load_questions(path=QUESTIONS_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def evaluate(retriever, questions: list[dict], k_values=(1, 3, 5)) -> tuple[dict, pd.DataFrame]:
    rows = []
    for q in questions:
        results = search(retriever, q["question"], top_k=10)
        ranked = [c.doc_id for c, _ in results]
        rank = next((i + 1 for i, d in enumerate(ranked) if d in q["relevant"]), None)
        rows.append({"id": q["id"], "question": q["question"], "rank": rank, "top_1": ranked[0]})
    df = pd.DataFrame(rows)
    summary = {f"hit@{k}": round((df["rank"] <= k).mean(), 3) for k in k_values}
    summary["MRR@10"] = round(df["rank"].map(lambda r: 1 / r if r else 0).mean(), 3)
    return summary, df
