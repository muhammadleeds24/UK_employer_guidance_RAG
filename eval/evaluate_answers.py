"""Answer-quality check for the full RAG pipeline (run on your PC with Ollama or Claude).

    python -m eval.evaluate_answers --backend ollama --model llama3.2
    python -m eval.evaluate_answers --backend claude

Measures, for each labelled question:
  - cited: the answer contains at least one [n] citation
  - cites_correct_source: a cited source is one of the labelled correct sections
  - refused_out_of_scope: for out-of-scope questions, the answer says it couldn't find it
Writes eval/answer_results.csv.
"""
import argparse
import json
import re

import pandas as pd

from src.config import ROOT
from src.generate import NOT_FOUND
from src.pipeline import ask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="ollama", choices=["ollama", "claude", "extractive"])
    p.add_argument("--model", default=None)
    args = p.parse_args()
    qs = [json.loads(l) for l in open(ROOT / "eval" / "questions.jsonl", encoding="utf-8")]
    oos = [json.loads(l) for l in open(ROOT / "eval" / "out_of_scope.jsonl", encoding="utf-8")]
    rows = []
    for q in qs + oos:
        out = ask(q["question"], backend=args.backend, model=args.model)
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", out["answer"])})
        cited_ids = [out["sources"][n - 1].doc_id for n in cited if 0 < n <= len(out["sources"])]
        rows.append({
            "id": q["id"], "question": q["question"], "answer": out["answer"],
            "in_scope": "relevant" in q,
            "cited": bool(cited),
            "cites_correct_source": any(d in q.get("relevant", []) for d in cited_ids) if "relevant" in q else None,
            "refused": NOT_FOUND.lower()[:30] in out["answer"].lower(),
        })
        print(f"{q['id']}: cited={rows[-1]['cited']} correct={rows[-1]['cites_correct_source']} refused={rows[-1]['refused']}")
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "eval" / "answer_results.csv", index=False)
    ins, out = df[df.in_scope], df[~df.in_scope]
    print(f"\nIn-scope answers with a citation:        {ins.cited.mean():.0%}")
    print(f"In-scope answers citing a correct source: {ins.cites_correct_source.mean():.0%}")
    print(f"In-scope questions wrongly refused:       {ins.refused.mean():.0%}")
    print(f"Out-of-scope questions correctly refused: {out.refused.mean():.0%}")


if __name__ == "__main__":
    main()
