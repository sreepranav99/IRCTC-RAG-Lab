import os
import json
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.chunkers import load_and_chunk_documents
from src.vector_store import RailwayVectorStore
from src.rag_pipeline import generate_answer
from src.evaluator import OfficialRagasEvaluator
from src.query_expansion import (
    expand_query_with_generated_answer,
    expand_query_with_multi_queries,
)

# Page Config
st.set_page_config(
    page_title="IRCTC RAG Evaluation Lab (Official Ragas)",
    page_icon="🚆",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "raw_data")
EVAL_FILE = os.path.join(BASE_DIR, "eval_questions.json")

# Load secrets from .env
load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)
api_key = os.environ.get("OPENAI_API_KEY", "").strip()


@st.cache_resource
def get_vector_store(chunk_method: str):
    """Caches the ChromaDB + BM25 index for each chunking method."""
    chunks = load_and_chunk_documents(DATA_DIR, method=chunk_method)
    store = RailwayVectorStore(chunks, collection_name=f"irctc_{chunk_method}")
    return store, len(chunks)


if "leaderboard" not in st.session_state:
    st.session_state.leaderboard = []


# ------------------------------------------------------------------
# SIDEBAR: Pipeline Configuration Controls
# ------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ RAG Pipeline Controls")
    
    if api_key and api_key != "your-openai-api-key-here":
        st.success("🔑 OpenAI API Key loaded from `.env`")
    else:
        st.error("⚠️ Set `OPENAI_API_KEY` inside your `.env` file and refresh.")
        
    model_name = st.selectbox("OpenAI Model", ["gpt-4o-mini", "gpt-4o"])
    
    st.divider()
    st.subheader("1. Chunking Method")
    chunk_label = st.selectbox(
        "Select Splitter",
        ["fixed", "recursive", "structure"],
        format_func=lambda x: {
            "fixed": "Fixed-Size (200 chars - Baseline)",
            "recursive": "Recursive Character (450 chars)",
            "structure": "Structure / Clause-Aware (Gold)"
        }[x]
    )

    st.subheader("2. Retrieval Method (ChromaDB)")
    retrieval_mode = st.selectbox(
        "Select Retriever",
        ["dense", "hybrid", "hybrid_rerank"],
        format_func=lambda x: {
            "dense": "Pure Dense Vector (ChromaDB)",
            "hybrid": "Hybrid (ChromaDB + BM25 + RRF)",
            "hybrid_rerank": "Hybrid + Cross-Encoder Reranker (2-Stage)"
        }[x]
    )

    st.subheader("3. Query Expansion")
    expansion_mode = st.selectbox(
        "Select Expansion Method",
        ["none", "hyde", "multi_combined"],
        format_func=lambda x: {
            "none": "None",
            "hyde": "HyDE (Generated Answer)",
            "multi_combined": "Multi-Query (Combined Final Query)",
        }[x]
    )

    top_k = st.slider("Top-K Chunks to Retrieve", min_value=1, max_value=6, value=4)

    with st.spinner(f"Indexing 7 official docs ({chunk_label})..."):
        vector_store, total_chunks = get_vector_store(chunk_label)
    
    st.success(f"Indexed **{total_chunks} chunks** into ChromaDB (`{chunk_label}`)")


# ------------------------------------------------------------------
# MAIN HEADER & TABS
# ------------------------------------------------------------------
st.title("🚆 Indian Railways / IRCTC RAG Lab")
st.caption("Powered by **ChromaDB**, **BM25 + RRF**, and the **Official Ragas Framework (`ragas.evaluate`)**.")

tab1, tab2 = st.tabs(["💬 Interactive Query Lab", "📊 Official Ragas Benchmark & Leaderboard"])


# ------------------------------------------------------------------
# TAB 1: INTERACTIVE QUERY LAB
# ------------------------------------------------------------------
with tab1:
    st.markdown("Ask any question about Indian Railways Refund Rules, Tatkal, Vande Bharat Sleeper (2026), Luggage limits, or the 60-day ARP circular.")

    sample_q = st.selectbox(
        "Quick Sample Questions (or type your own below):",
        [
            "-- Custom Question --",
            "What is the cancellation charge for a confirmed AC 3-Tier ticket if cancelled 3 days before departure?",
            "What did G.S.R. 41(E) introduce for Vande Bharat Sleeper Express cancellation within 8 hours?",
            "What is the free luggage allowance for AC 2-Tier and penalty for unbooked excess luggage?",
            "Will I get a refund automatically if my train is cancelled due to floods or track accidents?"
        ]
    )

    default_text = "" if sample_q == "-- Custom Question --" else sample_q
    user_query = st.text_input("Your Question:", value=default_text, placeholder="e.g. Can I board with a waitlisted e-ticket?")

    if st.button("Run Pipeline & Score with Ragas", type="primary"):
        if not api_key or api_key == "your-openai-api-key-here":
            st.error("Please set a valid OPENAI_API_KEY in your .env file and refresh.")
        elif not user_query.strip():
            st.warning("Please enter a question.")
        else:
            search_query = user_query

            if expansion_mode == "hyde":
                with st.spinner("Expanding query with generated hypothetical answer (HyDE)..."):
                    exp_res = expand_query_with_generated_answer(user_query, api_key=api_key, model_name=model_name)
                    search_query = exp_res["expanded_query"]
                with st.expander("✨ Expanded Query (Generated Hypothetical Answer)", expanded=True):
                    st.write(exp_res["hypothetical_answer"])

            elif expansion_mode == "multi_combined":
                with st.spinner("Generating 3 query variations and combining into final query..."):
                    exp_res = expand_query_with_multi_queries(user_query, api_key=api_key, model_name=model_name)
                    search_query = exp_res["combined_query"]
                with st.expander("✨ Expanded Combined Query (Original + 3 Variations)", expanded=True):
                    st.text(search_query)

            with st.spinner("Retrieving chunks and generating grounded answer..."):
                retrieved = vector_store.retrieve(search_query, mode=retrieval_mode, top_k=top_k, rerank_query=user_query)
                answer = generate_answer(user_query, retrieved, api_key=api_key, model_name=model_name)

            st.subheader("💡 Generated Answer")
            st.info(answer)

            with st.spinner("Running Official Ragas Evaluation (RAG Triad)..."):
                evaluator = OfficialRagasEvaluator(api_key=api_key, model_name=model_name)
                context_texts = [r["text"] for r in retrieved]
                scores = evaluator.evaluate_single_query(user_query, answer, context_texts)

            st.subheader("🎯 Official Ragas RAG Triad Scores")
            c1, c2, c3 = st.columns(3)
            c1.metric("Context Precision", f"{scores['context_precision']:.3f}")
            c2.metric("Faithfulness", f"{scores['faithfulness']:.3f}")
            c3.metric("Answer Relevancy", f"{scores['answer_relevancy']:.3f}")

            st.subheader(f"📄 Retrieved Chunks ({retrieval_mode.upper()})")
            for idx, r in enumerate(retrieved, 1):
                with st.expander(f"Rank #{idx} | Source: {r['source']} | Score: {r['score']}", expanded=(idx == 1)):
                    st.text(r["text"])


# ------------------------------------------------------------------
# TAB 2: GOLDEN BENCHMARK & LEADERBOARD
# ------------------------------------------------------------------
with tab2:
    st.subheader("Locked Golden Evaluation Dataset (6 Questions)")
    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    st.dataframe(pd.DataFrame(eval_data)[["id", "category", "question"]], use_container_width=True)

    exp_label = {
        "none": "None",
        "hyde": "HyDE (Gen Answer)",
        "multi_combined": "Multi-Query (Combined)",
    }[expansion_mode]
    st.markdown(f"**Current Active Configuration:** Chunker = `{chunk_label}` | Retriever = `{retrieval_mode}` | Expansion = `{exp_label}` | Top-K = `{top_k}` | Model = `{model_name}`")

    if st.button("🚀 Run Full Official Ragas Benchmark", type="primary"):
        if not api_key or api_key == "your-openai-api-key-here":
            st.error("Please set a valid OPENAI_API_KEY in your .env file and refresh.")
        else:
            progress = st.progress(0, text="Generating RAG answers for 6 benchmark questions...")
            records = []
            for i, item in enumerate(eval_data):
                q = item["question"]
                gt = item["ground_truth"]
                
                search_q = q
                if expansion_mode == "multi_combined":
                    search_q = expand_query_with_multi_queries(q, api_key=api_key, model_name=model_name)["combined_query"]
                elif expansion_mode == "hyde":
                    search_q = expand_query_with_generated_answer(q, api_key=api_key, model_name=model_name)["expanded_query"]
                    
                retrieved = vector_store.retrieve(search_q, mode=retrieval_mode, top_k=top_k, rerank_query=q)
                ans = generate_answer(q, retrieved, api_key=api_key, model_name=model_name)
                records.append({
                    "id": item["id"],
                    "category": item["category"],
                    "question": q,
                    "answer": ans,
                    "contexts": [r["text"] for r in retrieved],
                    "ground_truth": gt
                })
                progress.progress((i + 1) / len(eval_data), text=f"Generated answer {i+1}/{len(eval_data)}")

            with st.spinner("Running Official Ragas Evaluation across all 5 metrics (Triad + Recall + Correctness)..."):
                evaluator = OfficialRagasEvaluator(api_key=api_key, model_name=model_name)
                ragas_df = evaluator.evaluate_benchmark(records)

            # Build clean display dataframe
            def get_col(df, candidates):
                for c in candidates:
                    if c in df.columns:
                        return df[c].fillna(0.0).round(3)
                return pd.Series([0.0] * len(df))

            df_res = pd.DataFrame({
                "ID": [r["id"] for r in records],
                "Category": [r["category"] for r in records],
                "Context Precision": get_col(ragas_df, ["llm_context_precision_with_reference", "context_precision"]),
                "Faithfulness": get_col(ragas_df, ["faithfulness"]),
                "Answer Relevancy": get_col(ragas_df, ["answer_relevancy"]),
                "Context Recall": get_col(ragas_df, ["context_recall", "llm_context_recall"]),
                "Answer Correctness": get_col(ragas_df, ["answer_correctness"]),
                "Answer": [r["answer"] for r in records],
            })

            avg_prec = round(float(df_res["Context Precision"].mean()), 3)
            avg_faith = round(float(df_res["Faithfulness"].mean()), 3)
            avg_rel = round(float(df_res["Answer Relevancy"].mean()), 3)
            avg_rec = round(float(df_res["Context Recall"].mean()), 3)
            avg_corr = round(float(df_res["Answer Correctness"].mean()), 3)

            st.session_state.leaderboard.append({
                "Run #": len(st.session_state.leaderboard) + 1,
                "Chunker": chunk_label,
                "Retriever": retrieval_mode,
                "Query Expansion": exp_label,
                "Chunks": total_chunks,
                "Context Precision": avg_prec,
                "Faithfulness": avg_faith,
                "Answer Relevancy": avg_rel,
                "Context Recall": avg_rec,
                "Answer Correctness": avg_corr,
            })

            st.success(
                f"Official Ragas Complete! | Precision: {avg_prec} | Faithfulness: {avg_faith} | "
                f"Relevancy: {avg_rel} | Recall: {avg_rec} | Correctness: {avg_corr}"
            )
            st.dataframe(df_res, use_container_width=True)

    if st.session_state.leaderboard:
        st.divider()
        st.subheader("🏆 Experiment Leaderboard (Compare Your Runs)")
        st.dataframe(pd.DataFrame(st.session_state.leaderboard), use_container_width=True)
