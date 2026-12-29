# RAG APP - ask questions about your own PDF

Upload a PDF, ask a question, get an answer that quotes the document and names the page.
If the answer is not in the document, it replies exactly: "This is not covered in the documents I have."

## What each file does

| File | What it is |
|---|---|
| `test_llm.py` | Proves your Groq key works. Run this first. |
| `test_rag.py` | Checks that answers only use citations from retrieved pages. |
| `embeddings_demo.py` | Shows how a sentence becomes numbers. No key needed. |
| `build_index.py` | Turns a PDF into vectors saved on disk. Run once per document. |
| `rag.py` | Answers one question from the saved index, in the terminal. |
| `app.py` | The web page. This is the file that gets deployed. |
| `eval.py` | Scores how often the right page is found. This is your accuracy number. |
| `questions.json` | Your test questions. Replace the two examples with real ones. |

## Setup, once

    venv\Scripts\activate
    pip install -r requirements.txt

Then make a file called `.env` in this folder (in VS Code: File > New File, save as `.env`),
and put your key after `GROQ_API_KEY=`. Copy `.env.example` if you want the exact line.

## Run, in this order

    python test_llm.py
    python embeddings_demo.py
    python build_index.py "yourfile.pdf"
    python rag.py "when do I get my deposit back?"
    streamlit run app.py

## Tests

Run the citation validation tests without an API key:

    python -m unittest test_rag

## Accuracy

Retrieval hit@3 on my document: ____ / ____ questions (____ %)

Edit `questions.json`, then run `python eval.py "yourfile.pdf"` to get this number.
