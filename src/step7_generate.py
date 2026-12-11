"""Step 7: Generate Answer (LLM) using Google Gemini API.

Required pipeline rules:
- Answer ONLY from retrieved context
- Cite the page it came from (e.g., [Page X])
- Refuse if not in the document
"""

from typing import List

from google import genai
from google.genai import types

from src.config import GEMINI_API_KEY, GEMINI_MODEL, REFUSAL_MESSAGE
from src.step6_retrieve import RetrievedChunk


def get_gemini_client(api_key: str = GEMINI_API_KEY) -> genai.Client:
    """Create an authenticated Google GenAI client."""
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=<your-key> to .env "
            "or export it in your shell before running Step 7 / Step 8."
        )
    return genai.Client(api_key=api_key)


def _format_context(chunks: List[RetrievedChunk]) -> str:
    blocks = []
    for idx, ch in enumerate(chunks, start=1):
        blocks.append(f"[Chunk {idx} | Page {ch.page_number} | ID {ch.chunk_id}]\n{ch.text}")
    return "\n\n".join(blocks)


def generate_grounded_answer(
    question: str,
    chunks: List[RetrievedChunk],
    client: genai.Client,
    model_name: str = GEMINI_MODEL,
) -> str:
    """Step 7 (Required Pipeline B): Strict context-only answer with page citations or refusal."""
    context_str = _format_context(chunks)
    system_instruction = (
        "You are a strict document-grounded QA assistant. Follow these rules without exception:\n"
        "1. Answer ONLY using facts explicitly stated in the Retrieved Context below.\n"
        "2. Cite the exact page number(s) inline for every factual claim using [Page X].\n"
        "3. If the Retrieved Context does not contain enough information to answer the "
        "question accurately, you MUST refuse by replying with this exact sentence and nothing else:\n"
        f"{REFUSAL_MESSAGE}\n"
        "4. Never guess, extrapolate, or use outside knowledge."
    )
    user_prompt = (
        f"Retrieved Context:\n{context_str}\n\n"
        f"User Question: {question}\n\n"
        "Answer:"
    )

    response = client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,
        ),
    )
    return (response.text or "").strip()


def generate_naive_answer(
    question: str,
    chunks: List[RetrievedChunk],
    client: genai.Client,
    model_name: str = GEMINI_MODEL,
) -> str:
    """Pipeline A (Naive RAG Baseline): Plain prompt over dense top-3 chunks."""
    context_str = _format_context(chunks)
    user_prompt = (
        "Use the context below to answer the question concisely. "
        "Include page citations like [Page X] when available.\n\n"
        f"Context:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    response = client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=types.GenerateContentConfig(temperature=0.2),
    )
    return (response.text or "").strip()


def is_refusal_response(answer: str) -> bool:
    """Detect whether an LLM response refused to answer."""
    lowered = answer.lower()
    refusal_markers = [
        "cannot answer this question",
        "does not contain sufficient information",
        "not mentioned in the provided",
        "not found in the provided",
        "no information in the context",
        "cannot be answered from the provided",
        "not in the document",
        "context does not provide",
        "context does not contain",
    ]
    return any(marker in lowered for marker in refusal_markers)
