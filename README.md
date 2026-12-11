# Image-to-Text RAG Pipeline (`Cloud & AI Security Handbook`)

An end-to-end Retrieval-Augmented Generation (RAG) assistant over a **12-page image-only scanned PDF** (`data/cloud_ai_security_handbook.pdf`), implementing **exactly** the 8 required steps from the assignment specification.

## Pipeline Architecture (Steps 1–8)

### Indexing (Build Once)
1. **Load & Extract (`src/step1_ocr.py`)**: Renders every PDF page image via PyMuPDF and extracts text with `pytesseract` OCR while preserving `page_number` metadata.
2. **Clean (`src/step2_clean.py`)**: Applies **only** the 5 required cleaning operations:
   - Whitespace normalization
   - Repeated Header & Footer removal
   - Page Number removal from body text (retained in metadata)
   - Duplicate Text removal
   - Text Normalization (Unicode NFKC, quotes/dashes, ligatures, hyphenated line-breaks)
3. **Chunk (`src/step3_chunk.py`)**: Semantic Chunking using SBERT sentence embeddings and cosine-similarity breakpoint detection.
4. **Embed (`src/step4_embed.py`)**: Dense embeddings via Sentence Transformers (`all-MiniLM-L6-v2`).
5. **Vector Store (`src/step5_vectorstore.py`)**: Persistent ChromaDB collection (`./chroma_db`).

### Query Time (Every Question)
6. **Retrieve: Hybrid Search RAG (`src/step6_retrieve.py`)**: BM25 keyword search (`rank-bm25`) + ChromaDB dense search merged with **Reciprocal Rank Fusion (RRF)**, returning **Top K = 3** chunks.
7. **Generate Answer (`src/step7_generate.py`)**: Google Gemini API (`gemini-3.5-flash-lite`) instructed to:
   - Answer **only** from retrieved context
   - Cite exact page numbers (`[Page X]`)
   - Refuse explicitly when the answer is not in the document

### Evaluation
8. **Run Both Pipelines (`src/step8_evaluate.py`)**: Evaluates `data/golden_test_set.csv` across:
   - **A. Naive RAG baseline** (plain top-3 dense search)
   - **B. Required pipeline** (Steps 1–7 above)
   Computes **only** the 5 required metrics (`K = 3`):
   - `Hit Rate @ 3`
   - `MRR`
   - `Answer Correctness`
   - `Faithfulness`
   - `Refusal Rate`

---

## Setup

### 1. System Requirement
- **Tesseract OCR** (`brew install tesseract` on macOS)

### 2. Python Environment
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
```

### 3. Configure Gemini API Key
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your_api_key>
```

---

## Running from a Fresh Start (Steps 1–8 + Demo)

```bash
.venv/bin/python main.py --fresh
```

This will:
- Rebuild the ChromaDB vector store from scratch (Steps 1–5)
- Run Hybrid Search RRF retrieval (Step 6)
- Answer the **3 demo questions** + prompt for **+ 1 instructor question** (Step 7)
- Run Pipeline A vs Pipeline B evaluation over `data/golden_test_set.csv` (Step 8)
- Save evaluation outputs to `results.csv` and terminal blocks (Steps 1–8) to `terminal_output.txt`

### Ask a Single Question Later
```bash
.venv/bin/python main.py --ask "What is the SLA for revoking compromised IAM credentials?"
```

### Non-Interactive Fresh Run (CI / Scripted)
```bash
.venv/bin/python main.py --fresh --no-interactive --instructor-question "What is the RPO for Tier-1 services?"
```
