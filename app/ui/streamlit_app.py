"""Streamlit UI for MedGuide.

Two tabs:
  - Chat: ask questions, see answers with citation cards.
  - Sources: browse the indexed corpus.
  - Evaluation: load eval results JSON and display retrieval/generation metrics.
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from app.core.config import settings
from app.core.pipeline import answer_question
from app.retrieval.hybrid import get_retriever


st.set_page_config(page_title="MedGuide", page_icon="🩺", layout="wide")

# --- header ---
st.markdown(
    """
    <div style="padding:14px 18px;background:linear-gradient(90deg,#0f4c75,#3282b8);
    border-radius:8px;color:white;">
      <div style="font-size:24px;font-weight:700;">🩺 MedGuide</div>
      <div style="font-size:14px;opacity:.9;">
        Hybrid-retrieval RAG over public medical guidelines and drug labels.
        Answers are cited; this is general information, not medical advice.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_chat, tab_sources, tab_eval = st.tabs(["💬 Chat", "📚 Sources", "📊 Evaluation"])

# ============================================================
# Chat tab
# ============================================================
with tab_chat:
    if "history" not in st.session_state:
        st.session_state.history = []

    with st.sidebar:
        st.subheader("Configuration")
        st.write(f"**LLM provider:** `{settings.llm_provider}`")
        st.write(f"**Embedding:** `{settings.embed_model.split('/')[-1]}`")
        st.write(f"**PHI redaction:** {'on' if settings.enable_phi_redaction else 'off'}")
        st.divider()
        if st.button("Clear chat"):
            st.session_state.history = []
            st.rerun()

        st.caption(
            "MedGuide is a demo of HIPAA-aware patterns "
            "(PHI redaction, audit logging, optional local-only inference). "
            "It is not HIPAA-certified."
        )

    for turn in st.session_state.history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"], unsafe_allow_html=True)
            for cite in turn.get("citations", []):
                with st.expander(f"[{cite['index']}] {cite['title']} — {cite['source']}"):
                    if cite["section"]:
                        st.caption(f"Section: {cite['section']}")
                    st.write(cite["snippet"])

    user_q = st.chat_input("Ask a medical question (e.g., 'What are common side effects of metformin?')")
    if user_q:
        st.session_state.history.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving and reasoning..."):
                ans = answer_question(user_q)

            if ans.is_emergency:
                st.error(ans.answer)
            elif ans.is_out_of_scope:
                st.warning(ans.answer)
            else:
                # Grounding badge
                gs = ans.grounding_score
                color = "🟢" if gs >= 0.7 else ("🟡" if gs >= 0.45 else "🔴")
                st.caption(
                    f"{color} grounding {gs:.2f} · "
                    f"{len(ans.citations)} sources · "
                    f"{sum(ans.redaction_counts.values())} PHI items redacted"
                )
                st.markdown(ans.answer)

                if ans.unsupported_sentences:
                    with st.expander("⚠️ Sentences with weak source support"):
                        for s in ans.unsupported_sentences:
                            st.write(f"- {s}")

                for cite in ans.citations:
                    with st.expander(f"[{cite.index}] {cite.title} — {cite.source}"):
                        if cite.section:
                            st.caption(f"Section: {cite.section}")
                        st.write(cite.snippet)

            st.session_state.history.append({
                "role": "assistant",
                "content": ans.answer,
                "citations": [
                    {
                        "index": c.index, "source": c.source, "title": c.title,
                        "section": c.section, "snippet": c.snippet,
                    } for c in ans.citations
                ],
            })

# ============================================================
# Sources tab
# ============================================================
with tab_sources:
    st.subheader("Indexed corpus")
    try:
        retriever = get_retriever()
        files: dict[str, dict] = {}
        for c in retriever.chunks:
            f = files.setdefault(c.source, {"title": c.title, "chunks": 0, "chars": 0})
            f["chunks"] += 1
            f["chars"] += len(c.text)
        st.write(f"**{len(files)} documents · {len(retriever.chunks)} chunks**")
        for src, info in sorted(files.items()):
            with st.expander(f"📄 {info['title']} ({src})"):
                st.write(f"Chunks: {info['chunks']} · Characters: {info['chars']:,}")
    except FileNotFoundError:
        st.error("Index not built. Run `python -m scripts.build_index`.")

# ============================================================
# Evaluation tab
# ============================================================
with tab_eval:
    st.subheader("Evaluation results")
    eval_path = settings.eval_dir / "results.json"
    if not eval_path.exists():
        st.info("No evaluation results yet. Run `python -m scripts.run_eval` to generate them.")
    else:
        data = json.loads(eval_path.read_text())
        cols = st.columns(4)
        cols[0].metric("Recall@5", f"{data['retrieval']['recall_at_5']:.2%}")
        cols[1].metric("MRR@10", f"{data['retrieval']['mrr_at_10']:.3f}")
        cols[2].metric("Faithfulness", f"{data['generation']['faithfulness']:.2%}")
        cols[3].metric("Answer relevance", f"{data['generation']['answer_relevance']:.2%}")

        st.divider()
        st.subheader("Per-question detail")
        st.dataframe(data["per_question"], use_container_width=True)
