"""UK Employer Guidance Assistant: chat with GOV.UK employer guidance (RAG).

    streamlit run app/streamlit_app.py
"""
import os
import sys
from pathlib import Path

import requests
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.pipeline import ask, get_retriever  # noqa: E402

st.set_page_config(page_title="UK Employer Guidance Assistant", page_icon="🇬🇧", layout="wide")

EXAMPLES = [
    "How much statutory sick pay do I have to pay?",
    "Can my staff agree to work more than 48 hours a week?",
    "How long must someone work for me before they can claim unfair dismissal?",
    "How is statutory redundancy pay calculated?",
]


def ollama_models() -> list[str]:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


with st.sidebar:
    st.header("Settings")
    models = ollama_models()
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    options = (["Ollama (local)"] if models else []) + (["Claude (API)"] if has_key else []) + ["No LLM (show passages)"]
    if not has_key:
        options.append("Claude (API)")  # still selectable, but not the default without a key
    backend_label = st.radio("Answer with", options)
    backend = {"Ollama (local)": "ollama", "Claude (API)": "claude", "No LLM (show passages)": "extractive"}[backend_label]
    model = None
    if backend == "ollama":
        model = st.selectbox("Ollama model", models)
    elif backend == "claude":
        model = st.text_input("Claude model", "claude-haiku-5-5")
        st.caption("Needs the ANTHROPIC_API_KEY environment variable set on this computer.")
    if not models:
        st.info("Ollama not detected. Start Ollama and run `ollama pull llama3.2` to answer locally for free.")
    top_k = st.slider("Sources to retrieve", 3, 8, 5)
    st.divider()
    retriever, _ = get_retriever()
    st.caption(f"Retriever: {retriever.name} · {len(retriever.chunks)} chunks from 26 GOV.UK guides")
    st.caption("Contains public sector information licensed under the Open Government Licence v3.0. "
               "General guidance only, not legal advice.")

st.title("🇬🇧 UK Employer Guidance Assistant")
st.write("Ask about employing staff in the UK: pay, holidays, sick pay, parental leave, dismissal, redundancy and more. "
         "Answers come **only** from official GOV.UK guidance, with sources.")

if "history" not in st.session_state:
    st.session_state.history = []

cols = st.columns(len(EXAMPLES))
clicked = next((q for c, q in zip(cols, EXAMPLES) if c.button(q, use_container_width=True)), None)
question = st.chat_input("Ask a question about employing staff…") or clicked

for turn in st.session_state.history:
    st.chat_message("user").write(turn["q"])
    with st.chat_message("assistant"):
        st.markdown(turn["a"])
        if turn["sources"]:
            with st.expander("Sources"):
                for i, c in enumerate(turn["sources"], 1):
                    st.markdown(f"**[{i}] [{c.guide_title} – {c.section}]({c.url})**")
                    st.caption(c.text[:500] + ("…" if len(c.text) > 500 else ""))

if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching GOV.UK guidance…"):
            try:
                out = ask(question, backend=backend, model=model, top_k=top_k)
            except Exception as e:  # LLM not reachable, missing key, etc.
                out = {"answer": f"⚠️ Couldn't get an answer from the LLM: {e}", "sources": []}
        st.markdown(out["answer"])
        if out["sources"]:
            with st.expander("Sources", expanded=True):
                for i, c in enumerate(out["sources"], 1):
                    st.markdown(f"**[{i}] [{c.guide_title} – {c.section}]({c.url})**")
                    st.caption(c.text[:500] + ("…" if len(c.text) > 500 else ""))
    st.session_state.history.append({"q": question, "a": out["answer"], "sources": out["sources"]})
