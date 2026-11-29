import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import glob
import re
import math
from collections import Counter, defaultdict
from sentence_transformers import SentenceTransformer
import numpy as np

DATA_DIR = r"C:\Users\Admin\.gemini\antigravity\scratch\rag-evaluation-lab\raw_data"

# 1. Load All 7 Raw Official Documents
raw_files = glob.glob(os.path.join(DATA_DIR, "*.txt"))
print(f"Loaded {len(raw_files)} raw documents from {DATA_DIR}\n")

# 2. Chunking with Structure-Aware Recursive Splitter
chunks = []
chunk_metadata = []

def chunk_document(filename, text):
    basename = os.path.basename(filename)
    # Split by major double newlines or numbered sections
    sections = re.split(r"\n{2,}(?=[0-9A-Z\(\[])", text)
    doc_chunks = []
    
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        # If section is too long (> 800 chars), subdivide by lines
        if len(sec) > 800:
            sub_lines = sec.split("\n")
            buf = ""
            for line in sub_lines:
                if len(buf) + len(line) < 700:
                    buf += line + "\n"
                else:
                    if buf.strip():
                        doc_chunks.append(buf.strip())
                    buf = line + "\n"
            if buf.strip():
                doc_chunks.append(buf.strip())
        else:
            doc_chunks.append(sec)
            
    for i, c in enumerate(doc_chunks):
        chunks.append(c)
        chunk_metadata.append({"source": basename, "chunk_id": f"{basename}#chunk_{i}"})

for fpath in raw_files:
    with open(fpath, "r", encoding="utf-8") as f:
        chunk_document(fpath, f.read())

print(f"Total structured chunks generated across all 7 documents: {len(chunks)}")

# 3. Build Dense Embeddings (SentenceTransformer)
print("\n[Indexing] Encoding dense vectors with all-MiniLM-L6-v2...")
dense_model = SentenceTransformer("all-MiniLM-L6-v2")
doc_embeddings = dense_model.encode(chunks, normalize_embeddings=True)

# 4. Build BM25 Sparse Lexical Index (Clean Pure-Python BM25)
class BM25Index:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.doc_len = [len(self.tokenize(d)) for d in corpus]
        self.avg_doc_len = sum(self.doc_len) / len(corpus) if corpus else 1
        self.doc_freqs = defaultdict(int)
        self.inverted_index = defaultdict(list)
        
        for doc_id, doc in enumerate(corpus):
            tokens = self.tokenize(doc)
            token_counts = Counter(tokens)
            for token in token_counts:
                self.doc_freqs[token] += 1
                self.inverted_index[token].append((doc_id, token_counts[token]))
                
        self.idf = {}
        for token, freq in self.doc_freqs.items():
            self.idf[token] = math.log((len(corpus) - freq + 0.5) / (freq + 0.5) + 1.0)
            
    def tokenize(self, text):
        # Keep alphanumeric words and common symbols like G.S.R., numbers, dashes
        return re.findall(r"\b[A-Za-z0-9\.\-\(\)]+\b", text.lower())
        
    def search(self, query, top_k=5):
        q_tokens = self.tokenize(query)
        scores = defaultdict(float)
        for token in q_tokens:
            if token not in self.idf:
                continue
            idf_val = self.idf[token]
            for doc_id, tf in self.inverted_index[token]:
                dl = self.doc_len[doc_id]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * (dl / self.avg_doc_len))
                scores[doc_id] += idf_val * (numerator / denominator)
                
        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_docs[:top_k]

bm25_index = BM25Index(chunks)
print("[Indexing] BM25 inverted index created.")

# 5. Retrieval Functions
def dense_search(query, top_k=5):
    q_emb = dense_model.encode([query], normalize_embeddings=True)[0]
    sims = np.dot(doc_embeddings, q_emb)
    top_indices = np.argsort(sims)[::-1][:top_k]
    return [(idx, float(sims[idx])) for idx in top_indices]

def reciprocal_rank_fusion(dense_results, sparse_results, k=60, top_k=3):
    rrf_scores = defaultdict(float)
    
    # Dense ranks
    for rank, (doc_id, _) in enumerate(dense_results, start=1):
        rrf_scores[doc_id] += 1.0 / (k + rank)
        
    # Sparse ranks
    for rank, (doc_id, _) in enumerate(sparse_results, start=1):
        rrf_scores[doc_id] += 1.0 / (k + rank)
        
    sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_docs[:top_k]

# 6. Run Test Queries
test_queries = [
    ("Query 1 (Exact Statutory Code)", "What did G.S.R. 41(E) amend regarding Vande Bharat Sleeper cancellation?"),
    ("Query 2 (Exact Circular Number)", "What penalty does Commercial Circular No. 34 prescribe for unbooked excess luggage?"),
    ("Query 3 (Semantic / Synonyms)", "Will I get my money back if my train is terminated due to floods or accidents?")
]

print("\n" + "=" * 90)
print("RETRIEVAL SHOOTOUT: PURE DENSE vs. BM25 SPARSE vs. HYBRID RRF")
print("=" * 90)

for label, query in test_queries:
    print(f"\n>>> {label}")
    print(f"QUERY: \"{query}\"")
    print("-" * 90)
    
    dense_res = dense_search(query, top_k=5)
    sparse_res = bm25_index.search(query, top_k=5)
    fused_res = reciprocal_rank_fusion(dense_res, sparse_res, k=60, top_k=3)
    
    # Dense #1
    d_top_idx, d_top_score = dense_res[0]
    d_src = chunk_metadata[d_top_idx]['source']
    d_snippet = chunks[d_top_idx].replace('\n', ' ')[:120]
    print(f"[Dense  Top 1] (score: {d_top_score:.3f}) [{d_src}] -> \"{d_snippet}...\"")
    
    # Sparse #1
    if sparse_res:
        s_top_idx, s_top_score = sparse_res[0]
        s_src = chunk_metadata[s_top_idx]['source']
        s_snippet = chunks[s_top_idx].replace('\n', ' ')[:120]
        print(f"[Sparse Top 1] (score: {s_top_score:.3f}) [{s_src}] -> \"{s_snippet}...\"")
    else:
        print("[Sparse Top 1] (No matches)")
        
    # Fused #1
    f_top_idx, f_top_score = fused_res[0]
    f_src = chunk_metadata[f_top_idx]['source']
    f_snippet = chunks[f_top_idx].replace('\n', ' ')[:120]
    print(f"[HYBRID Top 1] (RRF:   {f_top_score:.5f}) [{f_src}] -> \"{f_snippet}...\"")

print("\n" + "=" * 90)
