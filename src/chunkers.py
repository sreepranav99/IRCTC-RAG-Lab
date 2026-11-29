import os
import glob
import re
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter


def chunk_fixed(text: str, source: str, chunk_size: int = 200, overlap: int = 30) -> List[Dict]:
    """
    Method 1: Naive Fixed-Size Chunking.
    Slices mechanically by character count regardless of words, sentences, or tables.
    """
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append({
                "id": f"{source}_fixed_{idx}",
                "text": chunk_text,
                "source": source,
                "method": "Fixed-Size (200 chars)"
            })
            idx += 1
        start += (chunk_size - overlap)
    return chunks


def chunk_recursive(text: str, source: str, chunk_size: int = 450, overlap: int = 50) -> List[Dict]:
    """
    Method 2: Recursive Character Splitting.
    Tries splitting by paragraph (\n\n), then line (\n), then word ( ).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    raw_chunks = splitter.split_text(text)
    return [
        {
            "id": f"{source}_recursive_{idx}",
            "text": c.strip(),
            "source": source,
            "method": "Recursive (450 chars)"
        }
        for idx, c in enumerate(raw_chunks) if c.strip()
    ]


def chunk_structure_aware(text: str, source: str) -> List[Dict]:
    """
    Method 3: Structure & Clause-Aware Splitting.
    Splits along numbered sections, statutory rules, or TDR reasons, preserving
    tables and prepending the document header so no chunk loses its parent context.
    """
    lines = text.strip().split("\n")
    # Extract the top document title/header (first 3 non-empty lines)
    header_lines = [l.strip() for l in lines[:5] if l.strip()][:3]
    doc_header = " | ".join(header_lines)

    # Split on numbered clauses (1., 2., 6., 6A.) or "REASON X:"
    pattern = r"(?=\n(?:[0-9]+[A-Z]?\.\s|REASON\s+[0-9]+:))"
    raw_sections = re.split(pattern, text)

    chunks = []
    idx = 0
    for sec in raw_sections:
        sec = sec.strip()
        if not sec:
            continue

        # If a single section is huge (> 1200 chars), subdivide cleanly on sub-rules like (1), (2)
        if len(sec) > 1200:
            sub_sec_header = sec.split("\n")[0].strip()
            sub_parts = re.split(r"(?=\n\(\d+\)\s|\n\d+\.\d+\s)", sec)
            for sub in sub_parts:
                sub = sub.strip()
                if not sub:
                    continue
                enriched_text = f"[Document: {doc_header}]\n[Section: {sub_sec_header}]\n{sub}"
                chunks.append({
                    "id": f"{source}_struct_{idx}",
                    "text": enriched_text,
                    "source": source,
                    "method": "Structure / Clause-Aware"
                })
                idx += 1
        else:
            enriched_text = f"[Document: {doc_header}]\n{sec}"
            chunks.append({
                "id": f"{source}_struct_{idx}",
                "text": enriched_text,
                "source": source,
                "method": "Structure / Clause-Aware"
            })
            idx += 1

    return chunks


def load_and_chunk_documents(data_dir: str, method: str = "recursive") -> List[Dict]:
    """
    Loads all .txt files in data_dir and chunks them using the selected strategy.
    """
    files = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
    all_chunks = []

    for fpath in files:
        basename = os.path.basename(fpath)
        with open(fpath, "r", encoding="utf-8") as f:
            text = f.read()

        if method == "fixed":
            all_chunks.extend(chunk_fixed(text, basename))
        elif method == "recursive":
            all_chunks.extend(chunk_recursive(text, basename))
        elif method == "structure":
            all_chunks.extend(chunk_structure_aware(text, basename))
        else:
            raise ValueError(f"Unknown chunking method: {method}")

    return all_chunks
