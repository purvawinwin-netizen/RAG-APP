# app.py
# The web page. Run locally with:   streamlit run app.py
# This is also the file Streamlit Community Cloud runs when you deploy.
#
# Nothing here re-implements the project - it calls the same functions as
# the terminal version, which is why the app and the CLI always agree.

import os
import tempfile
import traceback

import streamlit as st


# ---------------------------------------------------------------------------
# 1. Get the Groq key into the environment BEFORE rag is imported.
#
# Locally the key lives in .env. On Streamlit Community Cloud there is no .env:
# the key is either in the app's Settings -> Secrets box (st.secrets) or in the
# process environment. rag.py reads os.getenv("GROQ_API_KEY") when it is called,
# and this file sets the variable first so both routes end up in the same place.
# ---------------------------------------------------------------------------
def _read_api_key():
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key.strip()
    try:
        # st.secrets raises if no secrets are configured at all, so this is guarded.
        return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        return ""


_api_key = _read_api_key()
if _api_key:
    os.environ["GROQ_API_KEY"] = _api_key

# Imported after the key is in the environment, in case anything downstream
# builds its client at import time.
from build_index import chunks_from_pdf, embed_texts
from rag import answer_question, get_model

st.title("Ask your PDF")
st.caption("Answers come only from the document you upload, with the page they came from.")

if not _api_key:
    st.error(
        'No GROQ_API_KEY found. Add it in the app\'s Settings -> Secrets as: '
        'GROQ_API_KEY = "gsk_..."  then save and reboot the app.'
    )
    st.stop()


# ---------------------------------------------------------------------------
# 2. Caching.
#
# Streamlit re-runs this whole script on every interaction. The embedding model
# is cached once per process (cache_resource), and the per-PDF chunk+embed step
# is cached by the uploaded bytes (cache_data), so asking a second question does
# not re-embed the document.
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_embedding_model():
    return get_model()


@st.cache_data(show_spinner=False, max_entries=2)
def build_index(pdf_bytes):
    """PDF bytes -> (chunks, vectors). Cached on the bytes themselves."""
    # pypdf reads from a file on disk. Write it to /tmp, never the app directory:
    # the deployed working directory is the repo and is not a place for uploads.
    fd, path = tempfile.mkstemp(prefix="uploaded_", suffix=".pdf", dir="/tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(pdf_bytes)
        chunks = chunks_from_pdf(path)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

    if not chunks:
        return [], None

    vectors = embed_texts([c["text"] for c in chunks], model=load_embedding_model())
    return chunks, vectors


uploaded = st.file_uploader("Upload a PDF", type="pdf")
question = st.text_input("Your question")

if uploaded and question:
    try:
        with st.spinner("Reading the document..."):
            chunks, vectors = build_index(uploaded.getvalue())

        if not chunks:
            st.error(
                "No text found in that PDF. If it is a scan (photos of pages), "
                "pypdf cannot read it - use a PDF with real text."
            )
        else:
            with st.spinner("Thinking..."):
                result = answer_question(question, vectors, chunks)

            st.subheader(result["answer"])
            if result.get("found") and result.get("cited_page"):
                st.caption(f"Source: page {result['cited_page']}")

            # Showing the retrieved passages is what makes the answer checkable
            # instead of something you have to trust.
            with st.expander("Passages I looked at"):
                for p in result["passages"]:
                    st.write(f"**page {p['page']}** (score {p['score']:.3f})")
                    st.write(p["text"])
    except BaseException:
        # Never fail silently: BaseException also covers SystemExit, which
        # Streamlit treats as "stop quietly" with no error on the page.
        st.error("Something went wrong while answering. The full error is below.")
        st.code(traceback.format_exc())
