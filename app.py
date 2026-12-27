# app.py
# The web page. Run locally with:   streamlit run app.py
# This is also the file Streamlit Community Cloud runs when you deploy.
#
# Nothing here re-implements the project - it calls the same functions as
# the terminal version, which is why the app and the CLI always agree.

import streamlit as st

from build_index import chunks_from_pdf, embed_texts
from rag import answer_question, get_model

st.title("Ask your PDF")
st.caption("Answers come only from the document you upload, with the page they came from.")

uploaded = st.file_uploader("Upload a PDF", type="pdf")
question = st.text_input("Your question")

if uploaded and question:
    # Streamlit re-runs this whole script on every interaction. Without this
    # cache the PDF would be re-read and re-embedded on every question, which
    # takes seconds. Keying on name + size means a new upload rebuilds it and
    # the same upload reuses the work.
    key = (uploaded.name, uploaded.size)
    if st.session_state.get("index_key") != key:
        with st.spinner("Reading the document..."):
            # pypdf reads from a file on disk, so the upload goes to a temp file first.
            with open("uploaded.pdf", "wb") as f:
                f.write(uploaded.getbuffer())
            chunks = chunks_from_pdf("uploaded.pdf")
            # Pass in the shared model so it is loaded once per session, not once per upload.
            vectors = embed_texts([c["text"] for c in chunks], model=get_model())
        st.session_state["index_key"] = key
        st.session_state["chunks"] = chunks
        st.session_state["vectors"] = vectors

    chunks = st.session_state["chunks"]
    vectors = st.session_state["vectors"]

    with st.spinner("Thinking..."):
        result = answer_question(question, vectors, chunks)

    st.subheader(result["answer"])
    if result["found"] and result["cited_page"]:
        st.caption(f"Source: page {result['cited_page']}")

    # Showing the retrieved passages is what makes the answer checkable instead
    # of something you have to trust.
    with st.expander("Passages I looked at"):
        for p in result["passages"]:
            st.write(f"**page {p['page']}** (score {p['score']:.3f})")
            st.write(p["text"])
