# eval.py
# Scores retrieval honestly: how often does the right page land in the top 3?
# This number is what you put in the README, and what you quote in an interview.
#
# Run:  python eval.py "yourfile.pdf"
#
# No API key needed - this measures retrieval only, not the model's wording.

import json
import sys

from build_index import chunks_from_pdf, embed_texts
from rag import get_model, search

QUESTIONS_FILE = "questions.json"


def main():
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "document.pdf"

    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        questions = json.load(f)

    if not questions:
        raise SystemExit("questions.json is empty - add a few questions first.")

    chunks = chunks_from_pdf(pdf_path)
    # Pass in the shared model so it is loaded once, not once per file that needs it.
    vectors = embed_texts([c["text"] for c in chunks], model=get_model())

    hits = 0
    for item in questions:
        passages = search(item["question"], vectors, chunks, k=3)
        pages = [p["page"] for p in passages]
        hit = item["expected_page"] in pages
        hits += int(hit)
        print(f"{'HIT ' if hit else 'MISS'}  expected p{item['expected_page']:<3} top3={pages}  {item['question']}")

    total = len(questions)
    print()
    print(f"{hits}/{total} = {100 * hits / total:.0f}% of questions found the right page in the top 3")


if __name__ == "__main__":
    main()
