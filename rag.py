# rag.py
# The actual RAG step: question in, answer plus page number out, using only
# the PDF you indexed. RAG means retrieval-augmented generation - retrieve the
# relevant passages first, then let the model write an answer from them.
#
# Run:  python build_index.py "yourfile.pdf"      (once)
#       python rag.py "when do I get my deposit back?"

import json
import os
import sys

import numpy as np
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"  # see https://console.groq.com/docs/models

VECTORS_FILE = "index_vectors.npy"
CHUNKS_FILE = "index_chunks.json"

# How many chunks to hand the model. Five is a balance: enough that the answer
# is probably in there, few enough that the model is not tempted to wander.
TOP_K = 5

# The refusal is a fixed string, not something the model writes. A model asked
# to refuse will reword it every time, and a fixed sentence is testable.
REFUSAL = "This is not covered in the documents I have."

_model = None


def get_model():
    """Load the embedding model once per run, not once per question.

    Loading takes a few seconds, so in the Streamlit app this matters: without
    the cache every click would reload the model.
    """
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def load_index(vectors_file=VECTORS_FILE, chunks_file=CHUNKS_FILE):
    vectors = np.load(vectors_file)
    with open(chunks_file, encoding="utf-8") as f:
        chunks = json.load(f)
    return vectors, chunks


def search(question, vectors, chunks, k=TOP_K):
    """Return the k chunks whose meaning is closest to the question."""
    question_vector = get_model().encode([question], normalize_embeddings=True)[0]
    # One matrix multiply scores every chunk at once. Because both sides were
    # normalized, this dot product is the cosine similarity.
    scores = vectors @ question_vector
    top = np.argsort(scores)[::-1][:k]
    return [
        {"text": chunks[i]["text"], "page": chunks[i]["page"], "score": float(scores[i])}
        for i in top
    ]


def build_prompt(question, passages):
    """The system prompt is where RAG actually stops the model making things up."""
    excerpts = "\n\n".join(f"[page {p['page']}]\n{p['text']}" for p in passages)

    system = (
        "You answer questions using ONLY the excerpts below, which come from the user's document.\n"
        "Rules:\n"
        "1. If the excerpts do not contain the answer, set found to false and set answer to exactly: "
        f'"{REFUSAL}"\n'
        "2. Never use outside knowledge. Never guess.\n"
        "3. cited_page must be one of the page numbers shown in square brackets.\n"
        '4. Reply with JSON only, in this exact shape: '
        '{"answer": "...", "cited_page": 3, "found": true}'
    )
    user = f"Excerpts:\n{excerpts}\n\nQuestion: {question}"
    return system, user


def ask_groq(system, user):
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise SystemExit(
            "No GROQ_API_KEY found. Copy .env.example to .env and paste your key in."
        )

    client = Groq(api_key=api_key)
    reply = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        # temperature 0 means the same question gives the same answer. For a
        # document question we want the reliable answer, not a creative one.
        temperature=0,
    )
    return reply.choices[0].message.content


def parse_reply(raw):
    """Models sometimes wrap JSON in ``` fences or add a sentence before it.

    Taking everything between the first { and the last } recovers the object
    without depending on the model behaving perfectly.
    """
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1:
        return {"answer": raw.strip(), "cited_page": None, "found": False}
    try:
        data = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return {"answer": raw.strip(), "cited_page": None, "found": False}
    return {
        "answer": str(data.get("answer", "")).strip(),
        "cited_page": data.get("cited_page"),
        "found": bool(data.get("found", False)),
    }


def answer_question(question, vectors, chunks, k=TOP_K):
    """The whole pipeline in one function, so app.py and the terminal share it."""
    passages = search(question, vectors, chunks, k)
    system, user = build_prompt(question, passages)
    result = parse_reply(ask_groq(system, user))
    cited_page = result["cited_page"]
    valid_citation = (
        isinstance(cited_page, int)
        and not isinstance(cited_page, bool)
        and any(cited_page == passage["page"] for passage in passages)
    )

    # Enforce the refusal ourselves when the answer is not found or its
    # citation does not point to one of the retrieved passages.
    if not result["found"] or not valid_citation:
        result["found"] = False
        result["answer"] = REFUSAL
        result["cited_page"] = None

    result["passages"] = passages
    return result


def main():
    if len(sys.argv) < 2:
        print('Usage: python rag.py "your question"')
        raise SystemExit(1)

    question = " ".join(sys.argv[1:])
    vectors, chunks = load_index()
    result = answer_question(question, vectors, chunks)

    print()
    print(result["answer"])
    if result["found"] and result["cited_page"]:
        print(f"\n(page {result['cited_page']})")

    print("\nPassages it looked at:")
    for p in result["passages"]:
        print(f"  {p['score']:.3f}  page {p['page']}  {p['text'][:80]}...")


if __name__ == "__main__":
    main()
