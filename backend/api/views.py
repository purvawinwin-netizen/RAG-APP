import json
import os
import sys
import tempfile

import numpy as np
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from dotenv import load_dotenv

from .models import Chunk, Document

# Django is started from backend/, but build_index.py and rag.py sit one level up
# at the repo root. Putting the root on the import path lets us reuse them.
REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# rag.py calls load_dotenv() with no path, which looks in the current directory.
# The server runs from backend/, so the key would be missed. Loading the repo's
# .env here puts GROQ_API_KEY into the environment before any call needs it.
load_dotenv(os.path.join(REPO_ROOT, ".env"))

from build_index import chunks_from_pdf, embed_texts  # noqa: E402
from rag import answer_question, get_model  # noqa: E402


@csrf_exempt
def upload(request):
    """Take a PDF, store it as chunks with their embeddings."""
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=405)

    pdf = request.FILES.get("file")
    if not pdf:
        return JsonResponse(
            {"error": "No file sent. Send the PDF as a form field named 'file'."},
            status=400,
        )

    # pypdf needs a path on disk, so the upload goes to a temp file that is
    # deleted immediately after the text is read.
    fd, path = tempfile.mkstemp(suffix=".pdf")
    try:
        with os.fdopen(fd, "wb") as f:
            for block in pdf.chunks():
                f.write(block)
        chunks = chunks_from_pdf(path)
    except Exception as exc:
        return JsonResponse(
            {"error": f"Could not read that PDF: {type(exc).__name__}: {exc}"},
            status=400,
        )
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

    if not chunks:
        return JsonResponse(
            {
                "error": (
                    "No text found in that PDF. If it is a scan (photos of pages), "
                    "pypdf cannot read it - use a PDF with real text."
                )
            },
            status=400,
        )

    try:
        vectors = embed_texts([c["text"] for c in chunks], model=get_model())
    except Exception as exc:
        return JsonResponse(
            {"error": f"Embedding failed: {type(exc).__name__}: {exc}"}, status=500
        )

    document = Document.objects.create(
        filename=pdf.name,
        page_count=max(c["page"] for c in chunks),
    )
    Chunk.objects.bulk_create(
        [
            Chunk(
                document=document,
                page=chunk["page"],
                text=chunk["text"],
                embedding=vector.tolist(),
            )
            for chunk, vector in zip(chunks, vectors)
        ]
    )

    return JsonResponse(
        {
            "document_id": document.id,
            "filename": document.filename,
            "pages": document.page_count,
            "chunks": len(chunks),
        }
    )


@csrf_exempt
def ask(request):
    """Answer a question using only the chunks of one uploaded document."""
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=405)

    data = json.loads(request.body or "{}")
    question = (data.get("question") or "").strip()
    document_id = data.get("document_id")

    if not question:
        return JsonResponse({"error": "No question given"}, status=400)
    if not document_id:
        return JsonResponse(
            {"error": "No document_id given - upload the PDF first."}, status=400
        )

    rows = list(Chunk.objects.filter(document_id=document_id).order_by("id"))
    if not rows:
        return JsonResponse({"error": "That document has no text chunks."}, status=404)

    # Rebuild exactly the two things rag.answer_question expects: the vectors as
    # one matrix, and the chunks as plain dicts.
    vectors = np.asarray([row.embedding for row in rows], dtype=np.float32)
    chunks = [{"text": row.text, "page": row.page} for row in rows]

    try:
        result = answer_question(question, vectors, chunks)
    except SystemExit as exc:
        return JsonResponse({"error": str(exc)}, status=500)
    except Exception as exc:
        return JsonResponse(
            {"error": f"{type(exc).__name__}: {exc}"}, status=500
        )

    return JsonResponse(
        {
            "answer": result["answer"],
            "page": result.get("cited_page"),
            "found": result.get("found", False),
            # The passages are returned so the answer is checkable instead of
            # something you have to trust.
            "passages": [
                {
                    "page": p["page"],
                    "score": round(float(p["score"]), 3),
                    "text": p["text"][:400],
                }
                for p in result["passages"]
            ],
        }
    )