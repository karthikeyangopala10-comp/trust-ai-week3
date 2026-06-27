"""
TRUST-AI Week 3 — Live RAG Demo
Retrieve -> Augment -> Generate, built in plain Python.

Same concept as the Flowise 5-node pipeline:
  Document Loader      -> load_pdf()
  Text Splitter        -> chunk_text()
  HuggingFace Embeddings -> embed_chunks() (sentence-transformers, free, local)
  In-Memory Vector Store -> a Python list + numpy cosine similarity
  Conversational RAG Chain -> ask()
"""

import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
from anthropic import Anthropic

PDF_PATH = "sat_prep_guide.pdf"   # <-- upload your PDF with this exact name
CHUNK_SIZE = 500                   # characters per chunk, matches Slide 7
TOP_K = 3                          # how many chunks to retrieve per question

print("Loading embedding model (one-time, ~10-20 sec)...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")  # free, runs locally, no API key

client = Anthropic()  # reads ANTHROPIC_API_KEY from Replit Secrets


def load_pdf(path):
    """STEP 1: Document Loader -- reads the PDF, page by page."""
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


def chunk_text(text, size=CHUNK_SIZE):
    """STEP 2: Text Splitter -- breaks the doc into ~500-character chunks."""
    chunks = []
    for i in range(0, len(text), size):
        chunk = text[i:i + size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def embed_chunks(chunks):
    """STEP 3: HuggingFace Embeddings -- turns each chunk into a vector."""
    return embedder.encode(chunks)


def retrieve(question, chunks, chunk_vectors, k=TOP_K):
    """STEP 4 (part A): Vector Store search -- find the closest chunks by meaning."""
    q_vector = embedder.encode([question])[0]
    # cosine similarity between question vector and every chunk vector
    sims = np.dot(chunk_vectors, q_vector) / (
        np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(q_vector) + 1e-10
    )
    top_indices = np.argsort(sims)[::-1][:k]
    return [chunks[i] for i in top_indices]


def ask(question, chunks, chunk_vectors):
    """STEP 4 (part B) + STEP 5: Augment + Generate -- RAG Chain."""
    retrieved = retrieve(question, chunks, chunk_vectors)
    context = "\n\n---\n\n".join(retrieved)

    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on this document."

Context:
{context}

Question: {question}

Answer:"""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text, retrieved


if __name__ == "__main__":
    print(f"Loading {PDF_PATH}...")
    raw_text = load_pdf(PDF_PATH)
    chunks = chunk_text(raw_text)
    print(f"Split into {len(chunks)} chunks.")

    print("Embedding chunks (this is the 'Upsert' step)...")
    chunk_vectors = embed_chunks(chunks)
    print("Done. Vector store ready. ✅\n")

    print("=" * 50)
    print("RAG chatbot ready. Type a question (or 'quit' to exit).")
    print("=" * 50)

    while True:
        q = input("\nYour question: ")
        if q.lower() in ("quit", "exit"):
            break
        answer, sources = ask(q, chunks, chunk_vectors)
        print(f"\nAnswer: {answer}")
        print(f"\n(Retrieved {len(sources)} chunks to answer this)")
