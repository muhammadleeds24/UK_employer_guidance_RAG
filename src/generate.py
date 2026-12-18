"""Answer generation: build a grounded prompt from retrieved chunks and call an LLM.

Backends
- "ollama": a local model via Ollama (default; free, nothing leaves your PC). Start Ollama and
  pull a model first, e.g. `ollama pull llama3.2`.
- "claude": Anthropic API. Set the ANTHROPIC_API_KEY environment variable yourself; the key is
  never stored in this project.
- "extractive": no LLM; returns the most relevant sentences from the sources (used for testing).
"""
import os
import re

import requests

from src.chunking import Chunk
from src.retrieval import tokenize

SYSTEM_PROMPT = """You are an assistant for UK employers. Answer ONLY using the numbered GOV.UK sources provided.
Rules:
- Cite the sources you use in square brackets, e.g. [1] or [2][3], after the sentence they support.
- If the sources do not contain the answer, say: "I couldn't find this in the GOV.UK guidance I have." Do not guess.
- Be concise and practical: short paragraphs or bullet points, include figures and time limits exactly as written.
- This is general guidance, not legal advice."""

NOT_FOUND = "I couldn't find this in the GOV.UK guidance I have."


def build_prompt(question: str, results: list[tuple[Chunk, float]]) -> str:
    sources = "\n\n".join(
        f"[{i}] {c.guide_title} - {c.section} ({c.url})\n{c.text}" for i, (c, _) in enumerate(results, 1))
    return f"Sources:\n\n{sources}\n\nQuestion: {question}\n\nAnswer (with citations):"


def answer_ollama(prompt: str, model: str = "llama3.2", host: str = "http://localhost:11434") -> str:
    r = requests.post(f"{host}/api/chat", timeout=180, json={
        "model": model, "stream": False, "options": {"temperature": 0.1},
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def answer_claude(prompt: str, model: str = "claude-haiku-5-5") -> str:
    import anthropic  # optional dependency
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("Set the ANTHROPIC_API_KEY environment variable to use Claude.")
    msg = anthropic.Anthropic().messages.create(
        model=model, max_tokens=600, temperature=0.1, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in msg.content if b.type == "text").strip()


def answer_extractive(question: str, results: list[tuple[Chunk, float]], n_sentences: int = 3) -> str:
    """No-LLM fallback: the sentences that share the most words with the question, with citations."""
    q = set(tokenize(question))
    cands = []
    for i, (c, _) in enumerate(results[:3], 1):
        for s in re.split(r"(?<=[.!?])\s+|\n", c.text):
            s = s.strip(" -")
            if len(s.split()) >= 5:
                cands.append((len(q & set(tokenize(s))), -i, s, i))
    best = sorted(cands, reverse=True)[:n_sentences]
    if not best or best[0][0] == 0:
        return NOT_FOUND
    return " ".join(f"{s} [{i}]" for _, _, s, i in sorted(best, key=lambda x: -x[1]))


def generate_answer(question: str, results: list[tuple[Chunk, float]], backend: str = "ollama", model: str | None = None) -> str:
    if not results:
        return NOT_FOUND
    if backend == "extractive":
        return answer_extractive(question, results)
    prompt = build_prompt(question, results)
    if backend == "claude":
        return answer_claude(prompt, **({"model": model} if model else {}))
    return answer_ollama(prompt, **({"model": model} if model else {}))
