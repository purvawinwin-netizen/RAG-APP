# build_index.py
# Turns a PDF into numbers on disk, once. Asking questions later is then fast,
# because nothing gets re-embedded.
#
# Run:  python build_index.py "yourfile.pdf"
#
# Writes two files:
#   index_vectors.npy  - the numbers (fast for the computer to load)
#   index_chunks.json  - the text and page of each chunk (readable by you)

import json
import sys

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

# A chunk is the unit of retrieval. Too big and one chunk covers three topics,
# so the match is vague. Too small and it loses the sentence that gives it meaning.
# 1000 characters is roughly a long paragraph.
CHUNK_SIZE = 1000

# Consecutive chunks share 150 characters. Without this, a sentence that happens
# to sit exactly on a boundary gets cut in half and neither half answers anything.
OVERLAP = 150

VECTORS_FILE = "index_vectors.npy"
CHUNKS_FILE = "index_chunks.json"


def read_pdf_pages(pdf_path):
    """Return [(page_number, text)]. Pages start at 1, the same number the reader sees."""
    reader = PdfReader(pdf_path)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # PDF extraction leaves ragged newlines mid-sentence. Collapsing all
        # whitespace makes the text cleaner to read and cheaper to embed.
        text = " ".join(text.split())
        if text:
            pages.append((number, text))
    return pages


def chunk_text(text, page_number, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """Cut one page into overlapping pieces, remembering which page each came from."""
    step = chunk_size - overlap
    chunks = []
    start = 0
    while start < len(text):
        piece = text[start:start + chunk_size].strip()
        if len(piece) > 50:  # ignore slivers at the very end of a page
            chunks.append({"text": piece, "page": page_number})
        start += step
    return chunks


def chunks_from_pdf(pdf_path):
    """The whole PDF as a flat list of chunks, each tagged with its page."""
    chunks = []
    for page_number, text in read_pdf_pages(pdf_path):
        chunks.extend(chunk_text(text, page_number))
    return chunks


def embed_texts(texts, model=None):
    """One vector per text.

    normalize_embeddings=True scales every vector to length 1, which means a
    plain dot product later is already the cosine similarity. That is why
    rag.py can score thousands of chunks with a single matrix multiply.
    """
    model = model or SentenceTransformer(MODEL_NAME)
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


def main():
    if len(sys.argv) < 2:
        print('Usage: python build_index.py "yourfile.pdf"')
        raise SystemExit(1)

    pdf_path = sys.argv[1]
    chunks = chunks_from_pdf(pdf_path)
    if not chunks:
        raise SystemExit(
            "No text found in that PDF. If it is a scan (photos of pages), "
            "pypdf cannot read it - use a PDF with real text."
        )

    print(f"{len(chunks)} chunks from {pdf_path}")
    vectors = embed_texts([c["text"] for c in chunks])

    np.save(VECTORS_FILE, vectors)
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        # ensure_ascii=False keeps real characters instead of \u escapes, so the
        # json is still readable if you open it.
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"Saved {vectors.shape[0]} vectors of {vectors.shape[1]} numbers.")
    print(f"  {VECTORS_FILE}")
    print(f"  {CHUNKS_FILE}")


if __name__ == "__main__":
    main()
