import streamlit as st
import os
import sys

# Add project root to sys.path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pipeline import process_document_for_embeddings
from src.retrieve import retrieve_relevant_chunks
from src.llm import answer_query_with_llm

# Folder to save uploaded PDFs
UPLOAD_DIR = "uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

def main():
    st.title("📄 CiteBot - RAG Demo")
    st.write("Upload or select PDFs to ingest, tokenize, and generate embeddings.")

    # 1️⃣ Show existing PDFs
    existing_files = [f for f in os.listdir(UPLOAD_DIR) if f.endswith(".pdf")]
    selected_files = st.multiselect("Choose from existing PDFs", options=existing_files)

    # 2️⃣ Upload new PDFs
    uploaded_files = st.file_uploader(
        "Or upload new PDFs", type=["pdf"], accept_multiple_files=True
    )

    # Save uploaded files permanently
    if uploaded_files:
        for f in uploaded_files:
            save_path = os.path.join(UPLOAD_DIR, f.name)
            with open(save_path, "wb") as file_out:
                file_out.write(f.read())
            st.success(f"✅ Saved uploaded file: {f.name}")
            selected_files.append(f.name)  # Add uploaded file to selection

    # 3️⃣ Process selected files and generate embeddings
    if selected_files:
        st.subheader("Processing Selected PDFs...")
        for fname in selected_files:
            path = os.path.join(UPLOAD_DIR, fname)
            st.write(f"📘 Generating embeddings for {fname}...")

            try:
                emb_path = process_document_for_embeddings(path, fname)
                if emb_path and os.path.exists(emb_path):
                    st.success(f"✅ Embeddings Generated Successfully for {fname}")

                    # 4️⃣ Query input
                    st.subheader(f"Ask a question about: {fname}")
                    query = st.text_input("Enter your query here", key=fname)

                    if st.button("Submit Query", key=f"{fname}_btn") and query.strip() != "":
                        st.write("🔍 Retrieving top relevant chunks...")
                        try:
                            top_chunks = retrieve_relevant_chunks(query, fname, top_k=3)
                            answer = answer_query_with_llm(query, top_chunks)
                            st.write(answer)
                        except Exception as e:
                            st.error(f"⚠️ Error retrieving chunks: {e}")
                else:
                    st.error(f"❌ Oops! Something went wrong while generating embeddings for {fname}")
            except Exception as e:
                st.error(f"⚠️ Error processing {fname}: {e}")
    else:
        st.info("No files selected or uploaded.")

if __name__ == "__main__":
    main()
