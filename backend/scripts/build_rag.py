#!/usr/bin/env python3
"""
Build the RAG corpus for Crossfire.

Downloads and indexes:
1. ROCm 7.2.3 documentation (HIP runtime API)
2. MIOpen API reference
3. hipBLAS API reference
4. rocPRIM documentation
5. Curated HIPIFY translation examples

Outputs a ChromaDB collection with embedded chunks.

Usage:
    python scripts/build_rag.py --output ../chroma_db

Requirements:
    - ChromaDB running (locally or via docker-compose)
    - HuggingFace sentence-transformers (for embeddings)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from crossfire.config import settings
from crossfire.rag.corpus import CURATED_CHUNKS
from crossfire.rag.retriever import RAGRetriever

# ============================================================
# Build RAG corpus
# ============================================================

def build_rag_corpus(output_dir: str | None = None):
    """Build the RAG corpus from curated chunks."""
    output = output_dir or settings.chroma_persist_dir

    logger.info("=" * 60)
    logger.info("Building RAG corpus")
    logger.info("=" * 60)
    logger.info(f"Output: {output}")

    retriever = RAGRetriever(persist_dir=output)

    # Get current count
    initial_count = retriever.count()
    logger.info(f"Current corpus size: {initial_count} chunks")

    # Add curated chunks with stable chunk["id"]s to avoid duplicates
    ids = [chunk["id"] for chunk in CURATED_CHUNKS]
    documents = [chunk["text"] for chunk in CURATED_CHUNKS]
    metadatas = [chunk["metadata"] for chunk in CURATED_CHUNKS]

    logger.info(f"Adding {len(documents)} curated chunks...")
    retriever.add_documents(documents, metadatas=metadatas, ids=ids)

    final_count = retriever.count()
    logger.info(f"Final corpus size: {final_count} chunks (added {final_count - initial_count})")

    # Verify retrieval works
    logger.info("Verifying retrieval...")
    test_queries = [
        "cudaMalloc allocate memory",
        "cublasSgemm matrix multiply",
        "cudnn convolution forward",
        "__shfl_down_sync warp shuffle",
        "thrust reduce",
    ]
    for q in test_queries:
        chunks = retriever.retrieve(q, top_k=2)
        logger.info(f"  Query '{q}': {len(chunks)} chunks retrieved")
        if chunks:
            logger.info(f"    Top chunk: {chunks[0][:100]}...")

    logger.info("=" * 60)
    logger.info("RAG corpus build complete!")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Build RAG corpus from ROCm docs")
    parser.add_argument("--output", default=None,
                        help="ChromaDB persist directory (default: from settings)")
    args = parser.parse_args()

    build_rag_corpus(args.output)


if __name__ == "__main__":
    main()
