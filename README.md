# IRCTC-RAG-Lab 🚆

A modular, end-to-end **Retrieval-Augmented Generation (RAG) Evaluation Workbench** built on authentic Indian Railways & IRCTC statutory rules, Gazette notifications, and commercial circulars.

Designed to systematically A/B test **Chunking**, **Retrieval**, **Query Expansion**, and **2-Stage Cross-Encoder Reranking** using the **Official Ragas Framework** (`RAG Triad` + `Context Recall` + `Answer Correctness`) in an interactive Streamlit UI.

---

## Architecture

```mermaid
flowchart LR
    Docs["Raw Statutory Docs<br>(Gazettes, Circulars, PIB, TDR)"] --> Chunker["Chunker<br>(Fixed / Recursive / Structure)"]
    Chunker --> Chroma["ChromaDB (Dense)<br>all-MiniLM-L6-v2"]
    Chunker --> BM25["BM25 (Sparse)<br>Lexical Index"]

    Q["User Query"] --> QE["Query Expansion<br>(None / HyDE / Multi-Query)"]
    QE --> Chroma & BM25
    Chroma & BM25 --> RRF["Reciprocal Rank Fusion (k=60)"]
    RRF --> Rerank["Stage 2: Cross-Encoder Reranker<br>ms-marco-MiniLM-L-6-v2"]
    Rerank --> LLM["OpenAI Generator<br>(gpt-4o-mini / gpt-4o)"]
    LLM --> Ragas["Official Ragas Evaluator<br>(Triad + Recall + Correctness)"]
```

---

## Benchmark Progression (Official Ragas Metrics)

All configurations were evaluated against a locked 6-question golden benchmark covering statutory fee tables, exact notification codes (`G.S.R. 41(E)`, `Circular No. 10 of 2024`), negative conditions, and semantic synonyms:

| Stage | Chunking | Retrieval | Query Expansion | Chunks | Context Precision | Faithfulness | Answer Relevancy | Context Recall | Answer Correctness |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (Fixed + Dense)** | Fixed-Size (200 chars) | Dense Vector (ChromaDB) | None | 125 | 0.375 | 0.917 | 0.286 | 0.583 | 0.475 |
| **2. Recursive + Hybrid** | Recursive Character (450 chars) | Hybrid (Dense + BM25 + RRF) | None | 71 | 0.333 | 0.764 | 0.715 | 0.833 | 0.417 |
| **3. Structure + Hybrid** | Structure-Aware (Clause Regex) | Hybrid (Dense + BM25 + RRF) | None | 48 | 0.472 | **1.000** | 0.863 | 0.917 | 0.313 |
| **4. Structure + Hybrid + HyDE** | Structure-Aware (Clause Regex) | Hybrid (Dense + BM25 + RRF) | HyDE (Hypothetical Answer) | 48 | 0.555 | 0.875 | 0.861 | **1.000** | 0.429 |
| **5. Multi-Query + Hybrid + Rerank** | Structure-Aware (Clause Regex) | Hybrid RRF + Cross-Encoder Rerank | Multi-Query (Combined) | 48 | 0.764 | 0.875 | 0.841 | **1.000** | 0.651 |
| **6. Best: HyDE + Hybrid + Rerank 🏆** | Structure-Aware (Clause Regex) | Hybrid RRF + Cross-Encoder Rerank | HyDE (Hypothetical Answer) | 48 | **0.820** | 0.850 | **0.889** | **1.000** | **0.656** |

### Key Engineering Findings
* **Chunking:** Fixed and Recursive splitters severed legal conditions (e.g., *"more than 48 hours"*) from fee schedules (`₹180 for AC 3-Tier`). Structure-aware chunking reduced fragments from `125` to `48` self-contained clauses.
* **Hybrid Search (Dense + BM25 + RRF):** Rescued exact statutory identifiers (`G.S.R. 41(E)`, `Commercial Circular No. 34`) where pure cosine similarity failed.
* **HyDE vs. Multi-Query (Combined):** HyDE bridged vocabulary gaps (`"3 days"` $\rightarrow$ `"48 hours"`, `"floods"` $\rightarrow$ `"breaches"`) to hit **`1.000` Context Recall**, whereas concatenating 4 queries caused embedding dilution (`0.320` Precision before reranking).
* **Cross-Encoder Reranker:** Scoring the Top-12 RRF candidates against the original query with `ms-marco-MiniLM-L-6-v2` pushed `Context Precision` from `0.555` $\rightarrow$ **`0.820`**.
* **Ragas Evaluation:** Adding `Context Recall` and `Answer Correctness` exposed "polite refusals" that scored `1.0` on reference-free Faithfulness, and `RunConfig(max_workers=4, timeout=120, max_retries=5)` eliminated async timeout `NaN`s.

---

## Project Structure

```text
├── raw_data/                 # 7 official Indian Railways / IRCTC documents
├── src/
│   ├── chunkers.py           # Fixed, Recursive, and Structure-Aware splitters
│   ├── vector_store.py       # ChromaDB + BM25 + RRF + Cross-Encoder Reranker
│   ├── query_expansion.py    # HyDE (Generated Answer) & Multi-Query Expansion
│   ├── rag_pipeline.py       # Grounded OpenAI generation
│   └── evaluator.py          # Official Ragas evaluator with RunConfig
├── eval_questions.json       # 6 locked golden benchmark questions & ground truths
├── app.py                    # Streamlit UI (Interactive Lab + Benchmark Leaderboard)
├── .env.example              # Environment variable template
└── .gitignore                # Excludes .env, data/, __pycache__/
```

---

## Setup & Run

1. **Create `.env` from the template:**
   ```bash
   cp .env.example .env
   # Add your OPENAI_API_KEY inside .env
   ```
2. **Launch the Streamlit UI:**
   ```bash
   streamlit run app.py
   ```
