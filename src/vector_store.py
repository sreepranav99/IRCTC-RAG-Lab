import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import re
import math
from collections import Counter, defaultdict
from typing import List, Dict
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder


class BM25Index:
    """Pure-Python BM25 sparse lexical retriever."""
    def __init__(self, chunks: List[Dict], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks = chunks
        self.doc_len = [len(self._tokenize(c["text"])) for c in chunks]
        self.avg_doc_len = sum(self.doc_len) / len(chunks) if chunks else 1.0
        self.doc_freqs = defaultdict(int)
        self.inverted_index = defaultdict(list)

        for doc_idx, chunk in enumerate(chunks):
            tokens = self._tokenize(chunk["text"])
            counts = Counter(tokens)
            for token, tf in counts.items():
                self.doc_freqs[token] += 1
                self.inverted_index[token].append((doc_idx, tf))

        self.idf = {}
        n_docs = len(chunks)
        for token, freq in self.doc_freqs.items():
            self.idf[token] = math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\b[A-Za-z0-9\.\-\(\)]+\b", text.lower())

    def search(self, query: str, top_k: int = 10) -> List[tuple]:
        q_tokens = self._tokenize(query)
        scores = defaultdict(float)

        for token in q_tokens:
            if token not in self.idf:
                continue
            idf_val = self.idf[token]
            for doc_idx, tf in self.inverted_index[token]:
                dl = self.doc_len[doc_idx]
                num = tf * (self.k1 + 1)
                den = tf + self.k1 * (1 - self.b + self.b * (dl / self.avg_doc_len))
                scores[doc_idx] += idf_val * (num / den)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


class RailwayVectorStore:
    """
    Manages ChromaDB for Dense Vector Search and BM25 for Hybrid RRF Search.
    """
    def __init__(self, chunks: List[Dict], collection_name: str = "irctc_rag"):
        self.chunks = chunks
        try:
            self.embed_model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        except Exception:
            self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")

        try:
            self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", local_files_only=True)
        except Exception:
            self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        
        # Initialize ChromaDB Ephemeral Client (clean state per chunking experiment)
        self.chroma_client = chromadb.EphemeralClient()
        
        # Recreate collection if it exists
        try:
            self.chroma_client.delete_collection(name=collection_name)
        except Exception:
            pass
            
        self.collection = self.chroma_client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        # Generate dense embeddings & index into ChromaDB
        texts = [c["text"] for c in chunks]
        embeddings = self.embed_model.encode(texts, normalize_embeddings=True).tolist()
        ids = [c["id"] for c in chunks]
        metadatas = [{"source": c["source"], "method": c["method"], "idx": i} for i, c in enumerate(chunks)]

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

        # Build BM25 sparse index over the exact same chunks
        self.bm25 = BM25Index(chunks)

    def retrieve(self, query: str, mode: str = "dense", top_k: int = 4, rerank_query: str = None) -> List[Dict]:
        """
        Retrieves top_k chunks using either:
        - 'dense': Pure ChromaDB Cosine Similarity
        - 'hybrid': ChromaDB Dense + BM25 Sparse fused with Reciprocal Rank Fusion (k=60)
        - 'hybrid_rerank': Stage 1 Hybrid RRF (Top-12) -> Stage 2 Cross-Encoder Reranker (Top-K)
        """
        q_emb = self.embed_model.encode([query], normalize_embeddings=True).tolist()

        if mode == "dense":
            res = self.collection.query(
                query_embeddings=q_emb,
                n_results=top_k
            )
            results = []
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
                results.append({
                    "text": doc,
                    "source": meta["source"],
                    "score": round(1.0 - dist, 4),  # Convert cosine distance to similarity
                    "retrieval_mode": "Pure Dense (ChromaDB)"
                })
            return results

        elif mode in ("hybrid", "hybrid_rerank"):
            # Stage 1: Cast a wide net (Top-12 for rerank, or Top-10 for standard hybrid)
            candidate_k = min(12 if mode == "hybrid_rerank" else 10, len(self.chunks))
            dense_res = self.collection.query(query_embeddings=q_emb, n_results=candidate_k)
            dense_idx_list = [meta["idx"] for meta in dense_res["metadatas"][0]]

            sparse_res = self.bm25.search(query, top_k=candidate_k)
            sparse_idx_list = [doc_idx for doc_idx, _ in sparse_res]

            # Reciprocal Rank Fusion (RRF) with k=60
            k_const = 60
            rrf_scores = defaultdict(float)
            for rank, idx in enumerate(dense_idx_list, start=1):
                rrf_scores[idx] += 1.0 / (k_const + rank)
            for rank, idx in enumerate(sparse_idx_list, start=1):
                rrf_scores[idx] += 1.0 / (k_const + rank)

            fused_limit = candidate_k if mode == "hybrid_rerank" else top_k
            fused_ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:fused_limit]

            candidates = []
            for idx, rrf_score in fused_ranked:
                chunk = self.chunks[idx]
                candidates.append({
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "score": round(rrf_score, 5),
                    "retrieval_mode": "Hybrid (ChromaDB + BM25 + RRF)"
                })

            if mode == "hybrid":
                return candidates

            # Stage 2: Cross-Encoder Reranking (score against sharp original query)
            q_for_rerank = rerank_query if rerank_query else query
            pairs = [(q_for_rerank, c["text"]) for c in candidates]
            ce_scores = self.reranker.predict(pairs)

            for c, ce_score in zip(candidates, ce_scores):
                c["score"] = round(float(ce_score), 4)
                c["retrieval_mode"] = "Hybrid + Cross-Encoder Reranker"

            reranked = sorted(candidates, key=lambda x: x["score"], reverse=True)[:top_k]
            return reranked

        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")
