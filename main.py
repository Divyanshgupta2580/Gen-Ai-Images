"""Main CLI runner for the Image-to-Text RAG Pipeline (Steps 1-8).

Usage:
  .venv/bin/python main.py --fresh
  .venv/bin/python main.py --fresh --no-interactive
  .venv/bin/python main.py --fresh --instructor-question "What is the RPO target?"
  .venv/bin/python main.py --index-only
  .venv/bin/python main.py --ask "What is the SLA for revoking IAM credentials?"
"""

import argparse
from datetime import datetime
from io import StringIO
import platform
import sys
from typing import List, Optional

import pytesseract

from src.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    DEMO_QUESTIONS,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GOLDEN_TEST_SET_PATH,
    PDF_PATH,
    RESULTS_PATH,
    RRF_K,
    SBERT_MODEL_NAME,
    TERMINAL_OUTPUT_PATH,
    TOP_K,
)
from src.pdf_generator import generate_scanned_pdf
from src.step1_ocr import extract_text_from_pdf_images
from src.step2_clean import clean_pages
from src.step3_chunk import semantic_chunk_pages
from src.step4_embed import embed_chunks, get_embedding_model
from src.step5_vectorstore import build_vector_store, load_vector_store
from src.step6_retrieve import HybridRetriever
from src.step7_generate import generate_grounded_answer, get_gemini_client
from src.step8_evaluate import evaluate_pipelines


class TeeLogger:
    """Mirror printed terminal output to both stdout and an in-memory buffer."""

    def __init__(self) -> None:
        self.buffer = StringIO()
        self.stdout = sys.stdout

    def log(self, text: str = "") -> None:
        print(text, file=self.stdout, flush=True)
        print(text, file=self.buffer, flush=True)

    def save(self, path) -> None:
        path.write_text(self.buffer.getvalue(), encoding="utf-8")


def _print_banner(logger: TeeLogger, title: str) -> None:
    logger.log("\n" + "=" * 78)
    logger.log(title)
    logger.log("=" * 78)


def run_fresh_pipeline(
    index_only: bool = False,
    interactive: bool = True,
    instructor_question: Optional[str] = None,
) -> None:
    logger = TeeLogger()

    # Ensure 12-page scanned image-only PDF exists
    pdf_path = generate_scanned_pdf(PDF_PATH, force=False)

    # ------------------------------------------------------------------
    # STEP 0: RUN INFO
    # ------------------------------------------------------------------
    _print_banner(logger, "STEP 0: RUN INFO (Environment & Pipeline Configuration)")
    tess_ver = str(pytesseract.get_tesseract_version())
    logger.log(f"Timestamp               : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.log(f"Run Mode                : {'INDEX-ONLY (Steps 0-6)' if index_only else 'FRESH START (Steps 0-8)'}")
    logger.log(f"Python / OS             : {platform.python_version()} / {platform.system()} {platform.machine()}")
    logger.log(f"Tesseract OCR Version   : {tess_ver}")
    logger.log(f"Input Scanned PDF       : {pdf_path}")
    logger.log(f"SBERT Embedding Model   : {SBERT_MODEL_NAME}")
    logger.log(f"Vector Store            : ChromaDB ({CHROMA_DIR.name}/{CHROMA_COLLECTION_NAME})")
    logger.log(f"Retrieval               : Hybrid (BM25 + Dense + RRF k={RRF_K}), Top K={TOP_K}")
    logger.log(f"Generator LLM           : Google Gemini ({GEMINI_MODEL})")
    logger.log(f"Golden Test Set         : {GOLDEN_TEST_SET_PATH}")

    # ------------------------------------------------------------------
    # STEP 1: LOAD & EXTRACT (OCR)
    # ------------------------------------------------------------------
    _print_banner(logger, "STEP 1: LOAD & EXTRACT (Image -> Text via Tesseract OCR)")
    ocr_pages = extract_text_from_pdf_images(pdf_path)
    total_raw_chars = sum(len(p.raw_text) for p in ocr_pages)
    total_embedded_chars = sum(p.embedded_text_chars for p in ocr_pages)
    logger.log(f"Input PDF               : {pdf_path.name}")
    logger.log(f"Total Pages Processed   : {len(ocr_pages)}")
    logger.log(f"Embedded PDF Text Chars : {total_embedded_chars} (confirms image-only scanned PDF)")
    logger.log(f"Total Raw OCR Chars     : {total_raw_chars}")
    for p in ocr_pages[:3]:
        logger.log(
            f"  - Page {p.page_number:02d} | Image {p.image_size[0]}x{p.image_size[1]}px | "
            f"OCR chars: {len(p.raw_text)}"
        )
    if len(ocr_pages) > 3:
        logger.log(f"  ... ({len(ocr_pages) - 3} more pages extracted with page_number metadata)")

    # ------------------------------------------------------------------
    # STEP 2: CLEAN (EXACT 5 TOPICS)
    # ------------------------------------------------------------------
    _print_banner(
        logger,
        "STEP 2: CLEAN (Whitespace, Header & Footer, Page Number, Duplicate Text, Text Normalization)",
    )
    clean_report = clean_pages(ocr_pages)
    total_cleaned_chars = sum(p.cleaned_chars for p in clean_report.pages)
    logger.log(f"1. Whitespace collapsed (lines)  : {clean_report.whitespace_lines_collapsed}")
    logger.log(f"2. Headers & Footers removed     : {clean_report.headers_footers_removed}")
    logger.log(f"3. Page Numbers removed from text: {clean_report.page_numbers_removed}")
    logger.log(f"4. Duplicate Text lines removed  : {clean_report.duplicate_lines_removed}")
    logger.log(f"5. Text Normalization (pages)    : {clean_report.normalized_pages}")
    logger.log(f"Characters before -> after clean : {total_raw_chars} -> {total_cleaned_chars}")
    logger.log(
        f"Sample Cleaned Snippet (Page 1)  : {clean_report.pages[0].cleaned_text[:180].replace(chr(10), ' ')}..."
    )

    # ------------------------------------------------------------------
    # STEP 3: CHUNK (SEMANTIC CHUNKING)
    # ------------------------------------------------------------------
    _print_banner(logger, "STEP 3: CHUNK (Semantic Chunking via SBERT Sentence Similarity)")
    embed_model = get_embedding_model(SBERT_MODEL_NAME)
    chunks = semantic_chunk_pages(clean_report.pages, model=embed_model)
    avg_sents = sum(c.sentence_count for c in chunks) / len(chunks)
    avg_chars = sum(len(c.text) for c in chunks) / len(chunks)
    logger.log(f"Total Semantic Chunks   : {len(chunks)}")
    logger.log(f"Avg Sentences / Chunk   : {avg_sents:.2f}")
    logger.log(f"Avg Characters / Chunk  : {avg_chars:.1f}")
    for c in chunks[:3]:
        logger.log(
            f"  - {c.chunk_id} (Page {c.page_number:02d}, {c.sentence_count} sents): "
            f"{c.text[:110]}..."
        )

    # ------------------------------------------------------------------
    # STEP 4: EMBED (SENTENCE TRANSFORMERS - SBERT)
    # ------------------------------------------------------------------
    _print_banner(logger, f"STEP 4: EMBED (Sentence Transformers / SBERT: {SBERT_MODEL_NAME})")
    embeddings = embed_chunks(chunks, model=embed_model)
    logger.log(f"SBERT Model             : {SBERT_MODEL_NAME}")
    logger.log(f"Embedding Matrix Shape  : {embeddings.shape}")
    logger.log(f"Embedding Dtype         : {embeddings.dtype}")

    # ------------------------------------------------------------------
    # STEP 5: VECTOR STORE (CHROMADB)
    # ------------------------------------------------------------------
    _print_banner(logger, "STEP 5: VECTOR STORE (ChromaDB Persistent Collection)")
    collection = build_vector_store(
        chunks=chunks,
        embeddings=embeddings,
        chroma_dir=CHROMA_DIR,
        collection_name=CHROMA_COLLECTION_NAME,
        fresh=True,
    )
    logger.log(f"ChromaDB Directory      : {CHROMA_DIR}")
    logger.log(f"Collection Name         : {CHROMA_COLLECTION_NAME}")
    logger.log(f"Stored Vectors Count    : {collection.count()}")

    # ------------------------------------------------------------------
    # STEP 6: RETRIEVE (HYBRID SEARCH RAG: BM25 + DENSE + RRF, TOP K = 3)
    # ------------------------------------------------------------------
    _print_banner(
        logger,
        f"STEP 6: RETRIEVE (Hybrid Search: BM25 + Dense + Reciprocal Rank Fusion, Top K={TOP_K})",
    )
    retriever = HybridRetriever(collection=collection, embed_model=embed_model)
    sample_query = DEMO_QUESTIONS[0]
    retrieved = retriever.retrieve_hybrid_rrf(sample_query, top_k=TOP_K, rrf_k=RRF_K)
    logger.log(f"Sample Query            : {sample_query}")
    for rank, rc in enumerate(retrieved, start=1):
        logger.log(
            f"  [Top {rank}] {rc.chunk_id} | Page {rc.page_number:02d} | "
            f"RRF={rc.score:.5f} (DenseRank={rc.dense_rank}, BM25Rank={rc.bm25_rank})"
        )
        logger.log(f"          {rc.text[:150]}...")

    if index_only:
        logger.log("\n[--index-only mode] Skipping Steps 7 & 8 (Gemini API calls).")
        logger.save(TERMINAL_OUTPUT_PATH)
        return

    # ------------------------------------------------------------------
    # STEP 7: GENERATE ANSWER (LLM - GOOGLE GEMINI) — 3 DEMO QUESTIONS + 1 INSTRUCTOR
    # ------------------------------------------------------------------
    _print_banner(logger, f"STEP 7: GENERATE ANSWER (Gemini LLM: {GEMINI_MODEL} | Cite Page / Refuse)")
    client = get_gemini_client(GEMINI_API_KEY)

    demo_list: List[str] = list(DEMO_QUESTIONS)
    if instructor_question:
        demo_list.append(instructor_question.strip())
    elif interactive and sys.stdin.isatty():
        try:
            extra = input(
                "\nEnter +1 instructor demo question (or press Enter to skip): "
            ).strip()
            if extra:
                demo_list.append(extra)
        except EOFError:
            pass

    for idx, q in enumerate(demo_list, start=1):
        label = f"Demo Question {idx}" if idx <= len(DEMO_QUESTIONS) else "Instructor Question"
        top_chunks = retriever.retrieve_hybrid_rrf(q, top_k=TOP_K, rrf_k=RRF_K)
        answer = generate_grounded_answer(q, top_chunks, client=client, model_name=GEMINI_MODEL)
        pages_str = ", ".join(str(c.page_number) for c in top_chunks)
        logger.log(f"\n[{label}] {q}")
        logger.log(f"Retrieved Top-3 Pages   : [{pages_str}]")
        logger.log(f"Generated Answer        : {answer}")

    # ------------------------------------------------------------------
    # STEP 8: EVALUATION (PIPELINE A vs PIPELINE B, 5 REQUIRED METRICS)
    # ------------------------------------------------------------------
    _print_banner(
        logger,
        "STEP 8: EVALUATION (Golden Test Set: Pipeline A Naive vs Pipeline B Required, K=3)",
    )
    summaries, _ = evaluate_pipelines(
        retriever=retriever,
        client=client,
        test_csv_path=GOLDEN_TEST_SET_PATH,
        results_csv_path=RESULTS_PATH,
        model_name=GEMINI_MODEL,
    )

    logger.log(
        f"{'Pipeline':<26} | {'Hit Rate @ 3':>12} | {'MRR':>8} | "
        f"{'Answer Correctness':>18} | {'Faithfulness':>12} | {'Refusal Rate':>12}"
    )
    logger.log("-" * 102)
    for s in summaries:
        logger.log(
            f"{s.pipeline_name:<26} | {s.hit_rate_at_3:>12.4f} | {s.mrr:>8.4f} | "
            f"{s.answer_correctness:>18.4f} | {s.faithfulness:>12.4f} | {s.refusal_rate:>12.4f}"
        )

    logger.log(f"\nSaved per-question & summary evaluation results to: {RESULTS_PATH.name}")
    logger.log(
        f"RUN COMPLETE | Status: SUCCESS | Steps 0-8 finished | "
        f"Outputs saved: {RESULTS_PATH.name}, {TERMINAL_OUTPUT_PATH.name}"
    )
    logger.save(TERMINAL_OUTPUT_PATH)
    print(f"Saved complete Steps 0-8 terminal output to: {TERMINAL_OUTPUT_PATH.name}")


def run_single_query(question: str) -> None:
    """Query an existing ChromaDB index using Steps 6-7."""
    embed_model = get_embedding_model(SBERT_MODEL_NAME)
    collection = load_vector_store(CHROMA_DIR, CHROMA_COLLECTION_NAME)
    retriever = HybridRetriever(collection=collection, embed_model=embed_model)
    client = get_gemini_client(GEMINI_API_KEY)

    top_chunks = retriever.retrieve_hybrid_rrf(question, top_k=TOP_K, rrf_k=RRF_K)
    print(f"\nQuestion: {question}")
    print("Top-3 Hybrid RRF Retrieved Chunks:")
    for rank, ch in enumerate(top_chunks, start=1):
        print(f"  {rank}. [Page {ch.page_number} | {ch.chunk_id} | RRF={ch.score:.5f}] {ch.text[:130]}...")

    answer = generate_grounded_answer(question, top_chunks, client=client, model_name=GEMINI_MODEL)
    print(f"\nAnswer:\n{answer}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Image-to-Text RAG Pipeline (Steps 1-8)")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Run Steps 1-8 from a fresh start (rebuilds ChromaDB, runs demo & evaluation).",
    )
    parser.add_argument(
        "--index-only",
        action="store_true",
        help="Run Steps 1-6 only without calling Gemini API.",
    )
    parser.add_argument(
        "--no-interactive",
        action="store_true",
        help="Skip interactive prompt for +1 instructor question during --fresh.",
    )
    parser.add_argument(
        "--instructor-question",
        type=str,
        default=None,
        help="Provide +1 instructor question non-interactively during --fresh.",
    )
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        help="Ask a single question against the existing ChromaDB vector store.",
    )
    args = parser.parse_args()

    if args.ask:
        run_single_query(args.ask)
    else:
        run_fresh_pipeline(
            index_only=args.index_only,
            interactive=not args.no_interactive,
            instructor_question=args.instructor_question,
        )


if __name__ == "__main__":
    main()
