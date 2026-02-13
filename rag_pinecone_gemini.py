import os
import uuid
from typing import List, Dict, Any

from dotenv import load_dotenv
from pypdf import PdfReader
from pinecone import (
    Pinecone,
    ServerlessSpec,
    CloudProvider,
    AwsRegion,
)
from google import genai


load_dotenv()


PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "rag-demo-index")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
GEMINI_GEN_MODEL = os.getenv("GEMINI_GEN_MODEL", "gemini-2.0-flash")


def get_pinecone_client() -> Pinecone:
    if not PINECONE_API_KEY:
        raise RuntimeError("PINECONE_API_KEY is not set in the environment.")
    return Pinecone(api_key=PINECONE_API_KEY)


def get_gemini_client() -> genai.Client:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set in the environment.")
    return genai.Client(api_key=GEMINI_API_KEY)


def ensure_index(pc: Pinecone, dimension: int) -> str:
    """
    Create the Pinecone index if it doesn't exist yet.
    """
    existing_indexes = {idx.name: idx for idx in pc.list_indexes()}
    if PINECONE_INDEX_NAME not in existing_indexes:
        print(f"Creating Pinecone index '{PINECONE_INDEX_NAME}' with dimension={dimension}...")
        if PINECONE_CLOUD.lower() != "aws":
            raise ValueError("This example currently only configures AWS as the cloud provider.")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=dimension,
            spec=ServerlessSpec(
                cloud=CloudProvider.AWS,
                region=AwsRegion.US_EAST_1,
            ),
        )
    else:
        print(f"Using existing Pinecone index '{PINECONE_INDEX_NAME}'.")
    return PINECONE_INDEX_NAME


def embed_texts(client: genai.Client, texts: List[str]) -> List[List[float]]:
    """
    Use Gemini to create embeddings for a list of texts.
    """
    result = client.models.embed_content(
        model=GEMINI_EMBED_MODEL,
        contents=texts,
    )
    # result.embeddings is a list of {values: [...]}
    return [e.values for e in result.embeddings]


def chunk_text(text: str, max_tokens: int = 256) -> List[str]:
    """
    Very simple chunker based on words; for real apps you would want
    something that is token-aware.
    """
    words = text.split()
    chunks = []
    current: List[str] = []
    for w in words:
        current.append(w)
        if len(current) >= max_tokens:
            chunks.append(" ".join(current))
            current = []
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_documents(texts: List[str]) -> List[Dict[str, Any]]:
    """
    Take raw documents (strings) and turn them into small chunks with metadata.
    """
    docs: List[Dict[str, Any]] = []
    for doc_id, text in enumerate(texts):
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            docs.append(
                {
                    "id": f"doc-{doc_id}-chunk-{i}",
                    "text": chunk,
                    "metadata": {
                        "source_doc": str(doc_id),
                        "chunk_index": i,
                    },
                }
            )
    return docs


def ingest_corpus(corpus: List[str]) -> None:
    """
    Ingest a list of raw texts into Pinecone.
    """
    pc = get_pinecone_client()
    gemini_client = get_gemini_client()

    docs = build_documents(corpus)
    texts = [d["text"] for d in docs]
    print(f"Embedding {len(texts)} chunks with Gemini...")
    vectors = embed_texts(gemini_client, texts)

    if not vectors:
        raise RuntimeError("No embeddings were returned from Gemini.")

    dimension = len(vectors[0])
    index_name = ensure_index(pc, dimension=dimension)

    index = pc.Index(index_name)

    print(f"Upserting {len(vectors)} vectors into Pinecone index '{index_name}'...")
    to_upsert = []
    for doc, vec in zip(docs, vectors):
        to_upsert.append(
            (
                doc["id"],
                vec,
                {
                    "text": doc["text"],
                    **doc["metadata"],
                },
            )
        )

    index.upsert(vectors=to_upsert)
    print("Ingestion complete.")


def load_pdf_corpus(pdf_path: str) -> List[str]:
    """
    Load a PDF file and return a list of page texts.
    Empty pages are skipped.
    """
    reader = PdfReader(pdf_path)
    pages: List[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append(text)
    if not pages:
        raise RuntimeError(f"No text could be extracted from PDF: {pdf_path}")
    return pages


def retrieve_relevant_chunks(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    pc = get_pinecone_client()
    gemini_client = get_gemini_client()

    # Embed the query
    query_vec = embed_texts(gemini_client, [query])[0]

    # We assume the index already exists and has the right dimension
    index = pc.Index(PINECONE_INDEX_NAME)
    res = index.query(
        vector=query_vec,
        top_k=top_k,
        include_metadata=True,
    )

    hits: List[Dict[str, Any]] = []
    for match in res.matches:
        hits.append(
            {
                "id": match.id,
                "score": match.score,
                "text": match.metadata.get("text", ""),
                "metadata": match.metadata,
            }
        )
    return hits


def build_prompt(query: str, context_chunks: List[Dict[str, Any]]) -> str:
    context_text = "\n\n".join(
        [f"[Chunk {i}] {c['text']}" for i, c in enumerate(context_chunks, start=1)]
    )
    prompt = f"""You are an AI assistant with access to the following context from a knowledge base.

Context:
{context_text}

User question:
{query}

Using only the information in the context (plus your general world knowledge when necessary),
provide a clear, concise, and helpful answer. If the context does not contain enough information,
say that explicitly.
"""
    return prompt


def answer_with_rag(query: str, top_k: int = 5) -> str:
    gemini_client = get_gemini_client()
    chunks = retrieve_relevant_chunks(query, top_k=top_k)

    if not chunks:
        return "No relevant context found in the vector database."

    prompt = build_prompt(query, chunks)

    response = gemini_client.models.generate_content(
        model=GEMINI_GEN_MODEL,
        contents=prompt,
    )
    return response.text


def example_corpus() -> List[str]:
    """
    Tiny example corpus to show ingestion and querying.
    Replace with your own documents, or load files, etc.
    """
    return [
        "shanova is a kazhu from pottanpara",
    ]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Simple RAG with Pinecone + Gemini.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents into Pinecone.")
    ingest_parser.add_argument(
        "--use-example",
        action="store_true",
        help="Use the built-in example corpus.",
    )
    ingest_parser.add_argument(
        "--pdf-path",
        type=str,
        help="Path to a PDF file to ingest (e.g. data/AFCAT 2 2025.pdf).",
    )

    query_parser = subparsers.add_parser("query", help="Ask a question via RAG.")
    query_parser.add_argument("question", type=str, help="User question to answer.")
    query_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of retrieved chunks.",
    )

    args = parser.parse_args()

    if args.command == "ingest":
        if args.use_example and args.pdf_path:
            raise SystemExit("Use either --use-example or --pdf-path, not both.")

        if args.use_example:
            corpus = example_corpus()
        elif args.pdf_path:
            corpus = load_pdf_corpus(args.pdf_path)
        else:
            raise SystemExit(
                "You must provide --use-example or --pdf-path to specify what to ingest."
            )

        ingest_corpus(corpus)
    elif args.command == "query":
        print("Running RAG query...")
        answer = answer_with_rag(args.question, top_k=args.top_k)
        print("\n=== Answer ===\n")
        print(answer)


if __name__ == "__main__":
    main()

