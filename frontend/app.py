"""DocuMind AI — Clean, light-themed 5-page Streamlit UI backed solely by FastAPI."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.environ.get("DOCUMIND_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="DocuMind AI — Grounded Advanced RAG",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean light-theme corporate CSS styling
st.markdown(
    """
<style>
    .stApp { background-color: #F8FAFC; color: #0F172A; }
    [data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E2E8F0; }
    .dm-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .dm-badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        margin-right: 0.35rem;
    }
    .dm-badge-warn {
        background: #FFFBEB;
        color: #B45309;
        border: 1px solid #FDE68A;
    }
    .dm-badge-ok {
        background: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
    }
    .dm-cite-box {
        background: #F1F5F9;
        border-left: 3px solid #1D4ED8;
        padding: 0.55rem 0.85rem;
        border-radius: 6px;
        margin: 0.35rem 0;
        font-size: 0.9rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


def api_get(path: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        resp = requests.get(f"{API_BASE_URL}{path}", timeout=15)
        resp.raise_for_status()
        return resp.json(), None
    except Exception as exc:
        return None, f"Backend unreachable at `{API_BASE_URL}{path}` ({type(exc).__name__}: {exc})"


def api_post(path: str, payload: dict[str, Any], *, timeout: int = 60) -> tuple[dict[str, Any] | None, str | None]:
    try:
        resp = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=timeout)
        if not resp.ok:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            return None, f"API HTTP {resp.status_code}: {detail}"
        return resp.json(), None
    except Exception as exc:
        return None, f"Backend request failed ({type(exc).__name__}: {exc})"


@st.cache_data(ttl=15)
def fetch_initial_metadata() -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None, str | None]:
    health, h_err = api_get("/health")
    if h_err:
        return None, None, None, h_err
    docs, d_err = api_get("/documents")
    cfgs, c_err = api_get("/configurations")
    return health, docs, cfgs, d_err or c_err


def _render_answer_citations_and_evidence(res: dict[str, Any]) -> None:
    st.markdown(res.get("answer_text", ""))

    orig_q = str(res.get("question", "")).strip()
    eff_q = str(res.get("effective_retrieval_query", "")).strip()
    if eff_q and orig_q and eff_q != orig_q:
        st.caption(f"Expanded Retrieval Query: `{eff_q}`")

    status = res.get("grounded_status", "")
    provider_meta = res.get("provider_metadata", {})
    lat = res.get("latency", {})
    finish_reason = res.get("finish_reason")
    usage = res.get("token_usage") or {}

    prov_id = provider_meta.get("provider_id", "unknown")
    model_id = provider_meta.get("model_id", "unknown")
    prov_label = (
        f"Gemini ({model_id})"
        if prov_id == "gemini_openai_api"
        else f"Local Fallback ({model_id})"
    )

    meta_bits = [
        f"Status: **{status}**",
        f"Active Provider: **{prov_label}** [`{prov_id}`]",
        f"Mode: `{res.get('retrieval_mode')}` (`{res.get('score_scale')}`)",
        f"Total: **{lat.get('total_ms', 0):.2f} ms** "
        f"(Retrieval {lat.get('retrieval_ms', 0):.2f} ms | Gen {lat.get('generation_ms', 0):.2f} ms)",
    ]
    if finish_reason:
        meta_bits.append(f"Finish: `{finish_reason}`")
    if usage.get("total_tokens"):
        tok_str = f"{usage['total_tokens']}"
        if usage.get("prompt_tokens") is not None and usage.get("completion_tokens") is not None:
            tok_str += f" (in={usage['prompt_tokens']}, out={usage['completion_tokens']})"
        meta_bits.append(f"Tokens: `{tok_str}`")
    st.caption(" · ".join(meta_bits))

    if res.get("insufficiency_or_failure_reason"):
        st.info(f"Reasoning / Gate Notice: {res['insufficiency_or_failure_reason']}")

    citations = res.get("citations", [])
    if citations:
        st.markdown("**Verified Sources**")
        for cit in citations:
            s_num = cit.get("source_number", "?")
            warn_str = " ⚠️ Quality warning" if cit.get("quality_warnings") else ""
            st.markdown(
                f"<div class='dm-cite-box'><strong>[{s_num}] {cit.get('title')}</strong> "
                f"(<code>{cit.get('filename')}</code> — Physical Page <strong>{cit.get('page_number')}</strong>) "
                f"· score=<code>{cit.get('score', 0):.4f}</code>{warn_str}</div>",
                unsafe_allow_html=True,
            )

    evidence = res.get("supporting_evidence", [])
    if evidence:
        with st.expander(f"Inspect Supporting Retrieved Passages ({len(evidence)})", expanded=False):
            for ev in evidence:
                s_num = ev.get("source_number", ev.get("rank"))
                tag = "CITED" if ev.get("is_cited") else "Context"
                st.markdown(
                    f"**[{s_num}] ({tag}) {ev.get('title')} (`{ev.get('filename')}`, p.{ev.get('page_number')})** — "
                    f"Score: `{ev.get('score', 0):.4f}` · Components: `{ev.get('score_components', {})}`"
                )
                if ev.get("quality_warnings"):
                    st.warning(f"Source Page Warnings: {ev['quality_warnings']}")
                st.text(ev.get("full_text", ""))
                st.divider()


# Sidebar Navigation
with st.sidebar:
    st.title("📘 DocuMind AI")
    st.caption("Grounded Advanced RAG Studio")
    page = st.radio(
        "Navigation",
        [
            "Overview",
            "AI Research Assistant",
            "Knowledge Base",
            "Retrieval Playground",
            "Evaluation Dashboard",
        ],
    )
    st.divider()
    health_data, docs_data, cfgs_data, conn_err = fetch_initial_metadata()
    if conn_err:
        st.error("FastAPI Backend Offline")
        st.caption(conn_err)
    elif health_data:
        st.success("Backend Connected")
        llm_st = health_data.get("llm_status", {})
        rr_st = health_data.get("reranker_status", {})
        st.caption(f"Vectors: **{health_data.get('total_vectors', 0):,}** (`4` Qdrant collections)")
        st.caption(f"Reranker cached: **{'Yes' if rr_st.get('execution_ready') else 'No'}** (`{rr_st.get('model_id')}`)")
        if llm_st.get("external_transmission_authorized"):
            st.caption(
                f"Active LLM: `{llm_st.get('active_model_id')}` "
                f"(`{llm_st.get('active_provider_id')}` · Authorized)"
            )
        else:
            st.caption(f"Active LLM: `{llm_st.get('active_model_id')}` (Local Fallback)")
            st.caption("Gemini external calls gated off by policy.")


# ===========================================================================
# Page 1 — Overview
# ===========================================================================
if page == "Overview":
    st.header("DocuMind AI — Advanced RAG with Retrieval Optimization & Evaluation")
    st.markdown(
        "DocuMind AI is a modular, reproducible Retrieval-Augmented Generation workbench built over "
        "a curated 10-paper AI/NLP/ML technical knowledge base. It isolates four chunking strategies, "
        "combines dense semantic retrieval and Okapi BM25 keyword retrieval using Reciprocal Rank Fusion (RRF), "
        "applies ONNX cross-encoder reranking locally on CPU, and enforces strict numbered `[1]`/`[2]` citation grounding."
    )

    if health_data and cfgs_data:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Research PDFs", f"{health_data.get('total_documents', 10)}")
        c2.metric("Processed Pages", f"{health_data.get('total_pages', 224)}")
        c3.metric("Total Vectors", f"{health_data.get('total_vectors', 3675):,}")
        c4.metric("Chunking Strategies", f"{len(cfgs_data.get('strategies', []))}")
        c5.metric("Vector Dimensions", "384-D")

        st.subheader("System Architecture")
        st.code(
            """PDF Corpus (10 Papers, 224 Pages, SHA-256 Verified)
   ├── Chunkers: Fixed (708) | Overlap (793) | Recursive (796) | Semantic V2 (1,378)
   ├── Dense Embeddings: BAAI/bge-small-en-v1.5 (ONNX Quantized, 384-D, CPU threads=1)
   ├── Sparse Indexes: Okapi BM25 (FastEmbed SimpleTokenizer + Snowball Stemmer, 4 isolated indexes)
   ├── Storage: Single-Owner FastAPI Backend -> 4 Persistent Qdrant Local Collections
   └── Retrieval Pipeline:
         Dense / BM25 -> Reciprocal Rank Fusion (k=60) -> Cross-Encoder (Xenova/ms-marco-MiniLM-L-6-v2)
         -> Prompt Injection Defense -> Grounded LLM (Gemini 3.5 Flash-Lite / Local Extractive Fallback)
         -> Numbered [1]/[2] Citation & Physical Page Verification -> Streamlit 5-Page UI""",
            language="text",
        )

        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("Configured Chunk Collections")
            st.dataframe(pd.DataFrame(cfgs_data.get("strategies", [])), width="stretch", hide_index=True)
        with col_r:
            st.subheader("Models & Runtime Status")
            st.markdown(
                f"""
- **Embedding Model:** `{cfgs_data.get('embedding_model')}`
- **Cross-Encoder Reranker:** `{cfgs_data.get('reranker_model')}` (`Ready: {health_data.get('reranker_status', {}).get('execution_ready')}`)
- **BM25 Keyword Backend:** `fastembed_snowball_okapi` (`Ready: {health_data.get('bm25_ready')}`)
- **Primary Generative Model Target:** `{health_data.get('llm_status', {}).get('gemini_configured_model')}` (API key in `.env`: `{health_data.get('llm_status', {}).get('gemini_api_key_present')}`, External Authorized: `{health_data.get('llm_status', {}).get('external_transmission_authorized')}`)
- **Active Runtime Engine:** `{health_data.get('llm_status', {}).get('active_model_id')}` (`{health_data.get('llm_status', {}).get('active_provider_id')}` · Fallback: `{health_data.get('llm_status', {}).get('fallback_active')}`)
"""
            )
    else:
        st.warning("Start the FastAPI backend first to view live workspace metrics.")


# ===========================================================================
# Page 2 — AI Research Assistant
# ===========================================================================
elif page == "AI Research Assistant":
    st.header("AI Research Assistant")
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    col_cfg1, col_cfg2, col_cfg3, col_cfg4 = st.columns([1.2, 1.3, 0.8, 1.5])
    with col_cfg1:
        strategy = st.selectbox("Chunking Strategy", ["semantic", "recursive", "overlap", "fixed"], index=0)
    with col_cfg2:
        mode = st.selectbox("Retrieval Mode", ["hybrid_rerank", "hybrid", "dense_rerank", "dense", "bm25"], index=0)
    with col_cfg3:
        top_k = st.slider("Top-K", min_value=1, max_value=15, value=5)
    with col_cfg4:
        doc_options = {"All Documents (Corpus-Wide)": None}
        if docs_data:
            for d in docs_data.get("documents", []):
                doc_options[f"{d['title']} ({d['filename']})"] = d["document_id"]
        chosen_doc_label = st.selectbox("Document Filter", list(doc_options.keys()))
        document_id = doc_options[chosen_doc_label]

    c_opt1, c_opt2, c_opt3 = st.columns([1.5, 1.5, 1.0])
    llm_st = (health_data or {}).get("llm_status", {})
    ext_auth = bool(llm_st.get("external_transmission_authorized", False))
    with c_opt1:
        mode_labels = {
            "auto": f"auto ({llm_st.get('active_model_id', 'gemini-3.5-flash-lite')} Default)"
            if ext_auth
            else "auto (Local Fallback)",
            "gemini": "gemini (Gemini 3.5 Flash-Lite Only)",
            "local": "local (Local Extractive Fallback)",
        }
        llm_mode = st.selectbox(
            "LLM Provider Mode",
            ["auto", "gemini", "local"],
            index=0,
            format_func=lambda m: mode_labels.get(m, m),
        )
    with c_opt2:
        allow_ext = st.checkbox(
            "Authorize External Gemini + Corpus Transmission for Turn",
            value=ext_auth,
            disabled=not ext_auth,
            help="Enabled only when DOCUMIND_ALLOW_EXTERNAL_LLM=1 and DOCUMIND_ALLOW_EXTERNAL_CORPUS=1 are set.",
        )
    with c_opt3:
        if st.button("Clear Conversation", width="stretch"):
            st.session_state.chat_messages = []
            st.rerun()

    st.caption(
        f"Active Provider Status: **{llm_st.get('active_provider_id', 'unknown')}** "
        f"(`{llm_st.get('active_model_id', 'unknown')}`) · External Authorized: `{ext_auth}`"
    )

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and isinstance(msg.get("payload"), dict):
                _render_answer_citations_and_evidence(msg["payload"])
            else:
                st.markdown(msg["content"])

    user_q = st.chat_input("Ask a question grounded in your 10 research documents...")
    if user_q:
        st.session_state.chat_messages.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        history_payload = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.chat_messages[:-1]
            if m["role"] in ("user", "assistant")
        ]
        with st.chat_message("assistant"):
            with st.spinner("Retrieving passages & generating grounded response..."):
                res, err = api_post(
                    "/chat",
                    {
                        "question": user_q,
                        "strategy": strategy,
                        "mode": mode,
                        "top_k": top_k,
                        "document_id": document_id,
                        "conversation_history": history_payload,
                        "llm_mode": llm_mode,
                        "allow_external_llm": allow_ext,
                        "allow_external_corpus": allow_ext,
                    },
                )
            if err:
                st.error(err)
            elif res:
                _render_answer_citations_and_evidence(res)
                st.session_state.chat_messages.append(
                    {"role": "assistant", "content": res["answer_text"], "payload": res}
                )


# ===========================================================================
# Page 3 — Knowledge Base
# ===========================================================================
elif page == "Knowledge Base":
    st.header("Knowledge Base Explorer")
    if not docs_data:
        st.warning("Connect the FastAPI backend to browse document metadata.")
    else:
        docs = docs_data.get("documents", [])
        q_filter = st.text_input("Filter documents by title, filename, or topic keyword", value="")
        filtered = [
            d
            for d in docs
            if not q_filter.strip()
            or q_filter.lower() in f"{d.get('title','')} {d.get('filename','')} {d.get('document_type','')}".lower()
        ]
        rows = []
        for d in filtered:
            cc = d.get("chunk_counts_by_collection", {})
            rows.append(
                {
                    "Title": d.get("title"),
                    "Filename": d.get("filename"),
                    "Type": d.get("document_type"),
                    "Pages": d.get("page_count"),
                    "Words": d.get("cleaned_words"),
                    "Warnings": d.get("unresolved_warnings_count"),
                    "Fixed": cc.get("documind_fixed", 0),
                    "Overlap": cc.get("documind_overlap", 0),
                    "Recursive": cc.get("documind_recursive", 0),
                    "Semantic V2": cc.get("documind_semantic", 0),
                    "Document ID": d.get("document_id"),
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        st.subheader("Inspect Document Passages")
        c_k1, c_k2, c_k3 = st.columns([2.0, 2.0, 1.0])
        with c_k1:
            selected_title = st.selectbox(
                "Document",
                [f"{d['title']} ({d['filename']})" for d in docs],
            )
            sel_doc = next(d for d in docs if f"{d['title']} ({d['filename']})" == selected_title)
        with c_k2:
            passage_q = st.text_input("Search inside selected document", value="attention mechanism methodology")
        with c_k3:
            kb_strat = st.selectbox("Strategy", ["semantic", "recursive", "overlap", "fixed"], key="kb_strat")

        if st.button("Find Matching Passages"):
            sres, serr = api_post(
                "/search",
                {
                    "query": passage_q,
                    "strategy": kb_strat,
                    "mode": "hybrid_rerank",
                    "top_k": 5,
                    "document_id": sel_doc["document_id"],
                },
            )
            if serr:
                st.error(serr)
            elif sres:
                st.json(
                    {
                        "document_id": sel_doc["document_id"],
                        "publication_identifier": sel_doc.get("publication_identifier"),
                        "sha256": sel_doc.get("sha256"),
                        "cleaned_characters": sel_doc.get("cleaned_characters"),
                    }
                )
                for h in sres.get("hits", []):
                    with st.expander(f"Rank #{h['rank']} · p.{h['page_number']} · Score {h['score']:.4f} ({h['chunk_id']})"):
                        st.caption(f"Offsets: {h['cleaned_start_offset']}..{h['cleaned_end_offset']} · Warnings: {h['quality_warnings']}")
                        st.write(h["chunk_text"])


# ===========================================================================
# Page 4 — Retrieval Playground
# ===========================================================================
elif page == "Retrieval Playground":
    st.header("Retrieval Playground — Side-by-Side Comparison")
    st.caption(
        "Notice score scales differ cleanly by stage: Cosine `[0..1]`, BM25 Okapi `[0..∞)`, "
        "RRF Fusion `1/(60+rank)`, and Cross-Encoder raw logits (`approx -12..+12`)."
    )

    p_q = st.text_input(
        "Comparison Query",
        value="How does dense passage retrieval outperform BM25 on open-domain question answering?",
    )
    pc1, pc2, pc3 = st.columns([1.2, 1.0, 2.0])
    with pc1:
        p_strat = st.selectbox("Chunking Strategy", ["semantic", "recursive", "overlap", "fixed"], key="pg_strat")
    with pc2:
        p_topk = st.slider("Top-K", 1, 10, 5, key="pg_topk")
    with pc3:
        chosen_modes = st.multiselect(
            "Retrieval Modes",
            ["dense", "bm25", "dense_rerank", "hybrid", "hybrid_rerank"],
            default=["dense", "bm25", "hybrid", "hybrid_rerank"],
        )

    if st.button("Compare Retrieval Modes", type="primary") and p_q.strip() and chosen_modes:
        with st.spinner("Executing selected retrieval modes..."):
            cmp_res, cmp_err = api_post(
                "/playground/compare",
                {"query": p_q, "strategy": p_strat, "top_k": p_topk, "modes": chosen_modes},
                timeout=90,
            )
        if cmp_err:
            st.error(cmp_err)
        elif cmp_res:
            by_mode = cmp_res.get("results_by_mode", {})
            lat_rows = []
            for m_name, m_data in by_mode.items():
                lat = m_data["latency"]
                lat_rows.append(
                    {
                        "Mode": m_name,
                        "Score Scale": m_data["score_scale"],
                        "Total Retrieval (ms)": lat["retrieval_ms"],
                        "Dense (ms)": lat["dense_ms"],
                        "BM25 (ms)": lat["bm25_ms"],
                        "RRF Fusion (ms)": lat["fusion_ms"],
                        "Rerank (ms)": lat["rerank_ms"],
                    }
                )
            st.subheader("Stage Latency Comparison")
            st.dataframe(pd.DataFrame(lat_rows), width="stretch", hide_index=True)

            cols = st.columns(len(chosen_modes))
            for col_obj, m_name in zip(cols, chosen_modes):
                m_data = by_mode[m_name]
                with col_obj:
                    st.markdown(f"#### `{m_name}`")
                    st.caption(f"Scale: `{m_data['score_scale']}` · `{m_data['latency']['retrieval_ms']} ms`")
                    for h in m_data.get("hits", []):
                        delta = h.get("rank_delta_from_base")
                        delta_badge = f" (Δ {delta:+d})" if isinstance(delta, int) and delta != 0 else ""
                        with st.expander(f"#{h['rank']}{delta_badge} · {h['title']} p.{h['page_number']} ({h['score']:.4f})"):
                            st.caption(f"Components: `{h.get('score_components', {})}`")
                            st.caption(f"Chunk: `{h['chunk_id']}`")
                            st.write(h["chunk_text"])


# ===========================================================================
# Page 5 — Evaluation Dashboard & Dataset Manual Review
# ===========================================================================
elif page == "Evaluation Dashboard":
    st.header("Evaluation Dashboard & Golden Dataset Review")
    bench_data, bench_err = api_get("/benchmarks")
    eval_ds, _ = api_get("/evaluation/dataset")

    if bench_err:
        st.error(bench_err)
    elif bench_data:
        if bench_data.get("status") != "COMPLETED":
            st.warning(
                f"Benchmark Status: **{bench_data.get('status')}** — {bench_data.get('message', '')}"
            )
            ds_st = bench_data.get("dataset_status", {})
            c1, c2, c3 = st.columns(3)
            c1.metric("Draft Questions Authored", str(ds_st.get("question_count", 0)))
            c2.metric("Manually Approved", f"{ds_st.get('approved_count', 0)} / {ds_st.get('question_count', 0)}")
            c3.metric("Dataset Frozen", "Yes" if ds_st.get("frozen") else "Pending Review")
        else:
            st.success("Verified Real Benchmark Results Loaded")
            dev_rows = bench_data.get("development_experiments", [])
            if dev_rows:
                st.subheader("Development Experiments (EXP-01 .. EXP-07)")
                df_dev = pd.DataFrame(dev_rows)
                st.dataframe(df_dev, width="stretch", hide_index=True)
                chart_cols = [c for c in ("hit_rate_at_1", "hit_rate_at_3", "hit_rate_at_5", "mrr") if c in df_dev.columns]
                if chart_cols and "experiment_id" in df_dev.columns:
                    st.bar_chart(df_dev.set_index("experiment_id")[chart_cols])

            held_out = bench_data.get("held_out_evaluation")
            if held_out:
                st.subheader("Held-Out Unbiased Test Evaluation (30 Questions)")
                st.json(held_out)

    st.divider()
    st.subheader("Manual Verification Queue (50 Evaluation Questions)")
    questions = (eval_ds or {}).get("questions", [])
    if not questions:
        st.info("No draft evaluation dataset generated yet.")
    else:
        split_filter = st.selectbox("Split", ["ALL", "development", "held_out"])
        cat_filter = st.selectbox("Category", ["ALL", "factual", "conceptual", "comparison", "multi_document", "unanswerable"])
        for q_item in questions:
            if split_filter != "ALL" and q_item.get("split") != split_filter:
                continue
            if cat_filter != "ALL" and q_item.get("category") != cat_filter:
                continue
            qid = q_item["question_id"]
            st_badge = q_item.get("manual_verification_status", "PENDING_USER_REVIEW")
            with st.expander(f"[{qid}] ({q_item['split']} · {q_item['category']}) [{st_badge}] {q_item['question']}"):
                st.markdown(f"**Answerability:** `{q_item['answerability']}`")
                st.markdown(f"**Reference Answer:** {q_item['reference_answer']}")
                if q_item.get("expected_sources"):
                    for src in q_item["expected_sources"]:
                        st.caption(
                            f"Source: {src['title']} (`{src['document_id']}`, p.{src['page_number']}) "
                            f"· Verbatim Evidence Span: `{src['evidence_span']}`"
                        )
                if not eval_ds.get("frozen"):
                    col_a, col_b = st.columns([1.2, 2.0])
                    with col_a:
                        if st.button(f"Approve {qid}", key=f"approve_{qid}"):
                            upd, uerr = api_post(
                                "/evaluation/review",
                                {
                                    "question_id": qid,
                                    "manual_verification_status": "APPROVED",
                                    "reviewer_notes": "Approved via Streamlit Evaluation Review.",
                                    "freeze_if_all_approved": False,
                                },
                            )
                            if uerr:
                                st.error(uerr)
                            else:
                                st.success(f"{qid} approved.")
                                st.rerun()
                    with col_b:
                        st.caption(f"Current status: `{st_badge}`")
