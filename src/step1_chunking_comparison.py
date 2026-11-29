import os
import re

# Load the raw Gazette Notification file
DATA_DIR = r"C:\Users\Admin\.gemini\antigravity\scratch\rag-evaluation-lab\raw_data"
gazette_path = os.path.join(DATA_DIR, "01_gazette_refund_rules_2015_gsr836e.txt")

with open(gazette_path, "r", encoding="utf-8") as f:
    raw_text = f.read()

# Extract Rule 6: Cancellation charges on confirmed tickets
rule_6_start = raw_text.find("6. Cancellation charges on confirmed tickets")
rule_7_start = raw_text.find("7. Cancellation charges on RAC")
rule_6_text = raw_text[rule_6_start:rule_7_start].strip()

print("=" * 80)
print("ORIGINAL RAW TEXT OF RULE 6 (Statutory Cancellation Rules):")
print("=" * 80)
print(rule_6_text)
print("=" * 80 + "\n")


# ---------------------------------------------------------------------------
# METHOD 1: Naive Fixed-Size Chunking (Simulated CharacterTextSplitter)
# ---------------------------------------------------------------------------
def naive_fixed_chunker(text: str, chunk_size: int = 200, overlap: int = 30):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += (chunk_size - overlap)
    return chunks

fixed_chunks = naive_fixed_chunker(rule_6_text, chunk_size=200, overlap=30)

print(f"--- METHOD 1: NAIVE FIXED-SIZE CHUNKER (chunk_size=200, overlap=30) ---")
print(f"Total Chunks Generated: {len(fixed_chunks)}\n")
for i, chunk in enumerate(fixed_chunks, 1):
    print(f"[Chunk {i}] ({len(chunk)} chars):")
    print(f"'''{chunk}'''\n")


# ---------------------------------------------------------------------------
# METHOD 2: Recursive Character Splitter (Paragraph -> Line -> Word)
# ---------------------------------------------------------------------------
from langchain_text_splitters import RecursiveCharacterTextSplitter

recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)
recursive_chunks = recursive_splitter.split_text(rule_6_text)

print("=" * 80)
print(f"--- METHOD 2: RECURSIVE CHARACTER SPLITTER (chunk_size=400, overlap=50) ---")
print(f"Total Chunks Generated: {len(recursive_chunks)}\n")
for i, chunk in enumerate(recursive_chunks, 1):
    print(f"[Chunk {i}] ({len(chunk)} chars):")
    print(f"'''{chunk}'''\n")


# ---------------------------------------------------------------------------
# METHOD 3: Domain-Specific Legal Clause Splitter (Regex on sub-rules)
# ---------------------------------------------------------------------------
def legal_clause_splitter(text: str, parent_header: str = "Rule 6"):
    # Splits on legal sub-rules like (1), (2), (3), (4)
    pattern = r"(?=\(\d+\)\s)"
    raw_sub_rules = re.split(pattern, text)
    
    chunks = []
    header = raw_sub_rules[0].strip() # "6. Cancellation charges on confirmed tickets.—"
    
    for sub in raw_sub_rules[1:]:
        sub_text = sub.strip()
        if sub_text:
            # Prepend the rule header so the chunk is self-contained!
            full_chunk = f"{header}\n{sub_text}"
            chunks.append(full_chunk)
            
    return chunks

clause_chunks = legal_clause_splitter(rule_6_text)

print("=" * 80)
print(f"--- METHOD 3: STATUTORY CLAUSE-AWARE SPLITTER (Domain / Structure-Aware) ---")
print(f"Total Chunks Generated: {len(clause_chunks)}\n")
for i, chunk in enumerate(clause_chunks, 1):
    print(f"[Chunk {i}] ({len(chunk)} chars):")
    print(f"'''{chunk}'''\n")
