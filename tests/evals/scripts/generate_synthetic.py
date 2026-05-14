"""Generates synthetic Q&A pairs from text documents in ``tests/evals/corpus/``.

This repo's example corpus is Apollo 11 (specifically the mission report PDF
and transcript HTML files); pointing the script at a different ``corpus/``
directory yields synthetic Q&A for that corpus.

Uses Ragas 0.4.3 ``TestsetGenerator.generate_with_chunks`` with GPT-4o-mini
for generation + critic and ``text-embedding-3-small`` for the document
graph.  We pre-chunk with ``RecursiveCharacterTextSplitter`` and bypass
Ragas' default ``HeadlineSplitter`` (which raises on docs without
``headlines`` properties — a known 0.4.x sharp edge).

Results are appended to ``tests/evals/golden/qa_pairs.jsonl`` using the
canonical schema:

  ``{"id": "synNNN", "question": ..., "ground_truth": ...,
     "source": "synthetic", "tags": ["synthetic"]}``

Audio + image corpora are skipped on purpose — they're noisy under STT/OCR
and would poison the synthetic set.  Only text-based files (PDF, HTML, MD)
are read.

Usage:
  python -m tests.evals.scripts.generate_synthetic --dry-run
  python -m tests.evals.scripts.generate_synthetic --n 5
  python -m tests.evals.scripts.generate_synthetic --n 170
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import (
    BSHTMLLoader,
    PyPDFLoader,
)
from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Project root .env (sibling of pyproject.toml) — auto-loaded so OPENAI_API_KEY
# is available before any langchain_openai import touches os.environ.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")

CORPUS_ROOT = Path(__file__).resolve().parent.parent / "corpus"
QA_PATH = Path(__file__).resolve().parent.parent / "golden" / "qa_pairs.jsonl"

GENERATOR_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"

# Chunking targets ~600-token windows w/ 100-token overlap. Smaller than the
# 1k default to keep Ragas' per-chunk LLM calls cheap and give the synthesizer
# focused contexts rather than full PDF pages.
CHUNK_SIZE = 2400  # ~600 tokens at ~4 chars/token
CHUNK_OVERLAP = 400


def load_corpus_documents() -> list[LCDocument]:
    """Load the PDF + HTML corpus into LangChain ``Document`` objects.

    PDF pages come through as separate Documents from ``PyPDFLoader``.  HTML
    files are loaded via ``BSHTMLLoader`` (lighter than
    ``UnstructuredHTMLLoader`` — no extra deps).
    """
    docs: list[LCDocument] = []

    pdf_path = CORPUS_ROOT / "pdf" / "apollo_11_mission_report.pdf"
    if pdf_path.exists():
        print(f"  loading PDF: {pdf_path.name}", file=sys.stderr)
        docs.extend(PyPDFLoader(str(pdf_path)).load())

    transcripts_dir = CORPUS_ROOT / "transcripts"
    for html_path in sorted(transcripts_dir.glob("*.html")):
        print(f"  loading HTML: {html_path.name}", file=sys.stderr)
        docs.extend(BSHTMLLoader(str(html_path)).load())

    return docs


def split_into_chunks(docs: list[LCDocument]) -> list[LCDocument]:
    """Pre-chunk the corpus before handing it to Ragas.

    Bypasses Ragas' default ``HeadlineSplitter``, which raises ``ValueError``
    when the upstream ``HeadlinesExtractor`` couldn't find headlines in a
    document (common for transcript HTML).  Drops chunks that are too small
    to be useful — the SummaryExtractor downstream needs ~100+ tokens.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    # Drop tiny fragments (page numbers, single-line headings) that would
    # otherwise trigger Ragas filter warnings.
    return [c for c in chunks if len(c.page_content.strip()) >= 200]


def extract_qa_pairs(testset, id_prefix: str, start_index: int) -> list[dict]:
    """Convert a Ragas ``Testset`` into our on-disk schema.

    Ragas 0.4.x stores each sample as ``TestsetSample(eval_sample=SingleTurnSample(...))``
    where the question lives in ``user_input`` and the gold answer in
    ``reference``.  We discard the rest (contexts, synthesizer_name, persona)
    because the golden file only carries question + ground_truth + tags.
    """
    pairs: list[dict] = []
    for offset, sample in enumerate(testset.samples):
        eval_sample = sample.eval_sample
        question = (getattr(eval_sample, "user_input", None) or "").strip()
        answer = (getattr(eval_sample, "reference", None) or "").strip()
        if not question or not answer:
            # Ragas occasionally emits empty samples on parse failure — skip.
            continue
        pairs.append(
            {
                "id": f"{id_prefix}{start_index + offset:03d}",
                "question": question,
                "ground_truth": answer,
                "source": "synthetic",
                "tags": ["synthetic"],
            }
        )
    return pairs


def append_pairs(pairs: list[dict], path: Path) -> None:
    """Append one JSON object per line. Files are newline-terminated."""
    with path.open("a", encoding="utf-8") as fh:
        for pair in pairs:
            fh.write(json.dumps(pair, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--n",
        type=int,
        default=170,
        help="number of synthetic pairs to generate (default 170)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="load documents, print count, exit without API calls",
    )
    parser.add_argument(
        "--id-prefix",
        default="syn",
        help='ID prefix used to build "synNNN" rows (default "syn")',
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=1,
        help="first numeric suffix (default 1 → syn001)",
    )
    args = parser.parse_args(argv)

    docs = load_corpus_documents()
    print(f"loaded {len(docs)} source documents", file=sys.stderr)
    chunks = split_into_chunks(docs)
    print(
        f"split into {len(chunks)} chunks "
        f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})",
        file=sys.stderr,
    )

    if args.dry_run:
        print("dry-run: skipping generation", file=sys.stderr)
        return 0

    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set (looked in .env)", file=sys.stderr)
        return 2

    # Imported lazily so --dry-run stays free of network/SDK setup.
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.testset import TestsetGenerator

    # request_timeout + max_retries make us resilient to the transient
    # APIConnectionErrors we see during long generation runs; Ragas runs
    # dozens of parallel calls and any single network blip would otherwise
    # crash the whole testset.
    generator_llm = LangchainLLMWrapper(
        ChatOpenAI(model=GENERATOR_MODEL, request_timeout=60, max_retries=5)
    )
    generator_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model=EMBEDDING_MODEL, request_timeout=60, max_retries=5)
    )

    generator = TestsetGenerator(
        llm=generator_llm,
        embedding_model=generator_embeddings,
    )

    start = time.time()
    print(
        f"generating {args.n} pairs with {GENERATOR_MODEL} ...",
        file=sys.stderr,
    )
    testset = generator.generate_with_chunks(
        chunks=chunks,
        testset_size=args.n,
        raise_exceptions=False,
    )
    elapsed = time.time() - start
    print(f"generation finished in {elapsed:.1f}s", file=sys.stderr)

    pairs = extract_qa_pairs(
        testset, id_prefix=args.id_prefix, start_index=args.start_index
    )
    if not pairs:
        print("ERROR: no valid pairs extracted from Ragas testset", file=sys.stderr)
        return 1

    append_pairs(pairs, QA_PATH)
    print(
        f"OK: appended {len(pairs)} pairs to {QA_PATH.relative_to(PROJECT_ROOT)}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
