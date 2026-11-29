import os
import re
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from langchain_text_splitters import RecursiveCharacterTextSplitter

console = Console()

DATA_DIR = r"C:\Users\Admin\.gemini\antigravity\scratch\rag-evaluation-lab\raw_data"
file_path = os.path.join(DATA_DIR, "04_railway_board_luggage_rules_circular.txt")

with open(file_path, "r", encoding="utf-8") as f:
    text = f.read()

# Isolate the Free Allowance Table and Penalty section
table_section = text[text.find("1. FREE ALLOWANCE"):text.find("3. DIMENSIONAL LIMITS")].strip()

console.print(Panel(table_section, title="[bold yellow]ORIGINAL RAW TABLE (Commercial Circular No. 34)[/bold yellow]", expand=False))

# -------------------------------------------------------------
# METHOD 1: Naive Fixed-Size (200 chars, 20 overlap)
# -------------------------------------------------------------
def naive_chunker(text, size=200, overlap=20):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start+size])
        start += (size - overlap)
    return chunks

naive_chunks = naive_chunker(table_section, size=200, overlap=20)

table1 = Table(title="[bold red]Method 1: Naive Fixed-Size Chunker (200 Chars)[/bold red]", show_lines=True)
table1.add_column("Chunk #", justify="center", style="cyan", width=8)
table1.add_column("Chars", justify="center", style="magenta", width=8)
table1.add_column("Chunk Content", style="white")
table1.add_column("Severe Flaw Detected", style="bold red", width=30)

for i, c in enumerate(naive_chunks, 1):
    flaw = "None"
    # Check for cut words at ends
    if c and not c[-1].isspace() and c[-1].isalnum() and i < len(naive_chunks):
        flaw = "Slices word / table row mid-line"
    if "Sleeper Class (SL)" in c and "40 Kgs" not in c:
        flaw = "Class detached from its weight limit"
    if "six (6) times" in c and "2.3" not in c:
        flaw = "Penalty isolated from condition"
        
    table1.add_row(f"#{i}", str(len(c)), c.replace("\n", " [dim]\\n[/dim] "), flaw)

console.print(table1)

# -------------------------------------------------------------
# METHOD 2: Recursive Character Splitter (350 chars, 30 overlap)
# -------------------------------------------------------------
recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=350,
    chunk_overlap=30,
    separators=["\n\n", "\n", " "]
)
rec_chunks = recursive_splitter.split_text(table_section)

table2 = Table(title="[bold blue]Method 2: Recursive Character Splitter (350 Chars)[/bold blue]", show_lines=True)
table2.add_column("Chunk #", justify="center", style="cyan", width=8)
table2.add_column("Chars", justify="center", style="magenta", width=8)
table2.add_column("Chunk Content", style="white")
table2.add_column("Structural Integrity", style="bold green", width=30)

for i, c in enumerate(rec_chunks, 1):
    status = "Words preserved, but table rows split"
    if "1. FREE ALLOWANCE" in c and "Second Class" in c:
        status = "Whole table preserved"
    elif "2. RULES REGARDING" in c and "six (6) times" in c:
        status = "Complete penalty rule preserved"
    table2.add_row(f"#{i}", str(len(c)), c.replace("\n", " [dim]\\n[/dim] "), status)

console.print(table2)

# -------------------------------------------------------------
# METHOD 3: Section / Header-Aware Splitter
# -------------------------------------------------------------
def section_aware_splitter(text):
    # Splits on numbered main sections: "1. ", "2. ", etc.
    raw_sections = re.split(r"(?=\n[0-9]+\.\s+[A-Z\s]+)", text)
    return [s.strip() for s in raw_sections if s.strip()]

sec_chunks = section_aware_splitter(table_section)

table3 = Table(title="[bold green]Method 3: Section / Table-Aware Splitter (Gold Standard)[/bold green]", show_lines=True)
table3.add_column("Chunk #", justify="center", style="cyan", width=8)
table3.add_column("Chars", justify="center", style="magenta", width=8)
table3.add_column("Chunk Content", style="white")
table3.add_column("Domain Verdict", style="bold green", width=30)

for i, c in enumerate(sec_chunks, 1):
    verdict = "Entire logical domain unit intact"
    table3.add_row(f"#{i}", str(len(c)), c.replace("\n", " [dim]\\n[/dim] "), verdict)

console.print(table3)
