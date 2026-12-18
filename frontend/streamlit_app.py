
import requests
import streamlit as st
from dotenv import load_dotenv

# Load environment variables before importing the API client.
load_dotenv()

from frontend.api_client import (
    ask_question,
    check_health,
    delete_document,
    list_documents,
    upload_document,
)

# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Enterprise GenAI Knowledge Assistant")

st.markdown(
    """
    Search your enterprise documents and get answers
    powered by Retrieval-Augmented Generation (RAG).
    """
)

# --------------------------------------------------
# Session state
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:
    st.header("System Status")

    try:
        health = check_health()
        st.success(f"API: {health.get('status', 'Connected')}")
    except requests.RequestException:
        st.error("API: Disconnected")

    st.divider()

    st.header("Supported Documents")
    st.caption("PDF · DOCX · TXT · CSV · XLSX")
    st.caption("Maximum upload size: 10 MB")

    st.divider()

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Enterprise Knowledge Assistant | v0.8.0")


# --------------------------------------------------
# Main interface
# --------------------------------------------------

tab_chat, tab_documents = st.tabs(
    ["💬 Ask Questions", "📁 Manage Documents"]
)


# --------------------------------------------------
# Chat interface
# --------------------------------------------------

with tab_chat:
    st.subheader("Ask your knowledge base")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("View source references"):
                    for index, source in enumerate(
                        message["sources"], start=1
                    ):
                        st.markdown(f"**Source {index}**")
                        st.json(source)

    with st.form("question_form", clear_on_submit=True):
        question = st.text_area(
            "Enter your question",
            placeholder="Example: What are the company's primary products?",
            height=100,
        )

        submitted = st.form_submit_button(
            "Ask Assistant",
            type="primary",
        )

    if submitted:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": question,
                }
            )

            with st.spinner(
                "Searching documents and generating an answer..."
            ):
                try:
                    result = ask_question(question)

                    answer = result.get(
                        "answer",
                        "The API did not return an answer.",
                    )

                    sources = result.get("sources", [])

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        }
                    )

                    st.rerun()

                except requests.RequestException as error:
                    st.error(f"Unable to get an answer: {error}")


# --------------------------------------------------
# Document management
# --------------------------------------------------

with tab_documents:
    st.subheader("Upload Documents")

    uploaded_file = st.file_uploader(
        "Choose a document",
        type=["pdf", "docx", "txt", "csv", "xlsx"],
    )

    if st.button(
        "Upload and Index Document",
        type="primary",
    ):
        if uploaded_file is None:
            st.warning("Please select a document first.")
        else:
            with st.spinner("Uploading and indexing document..."):
                try:
                    result = upload_document(uploaded_file)

                    st.success("Document uploaded successfully!")

                    st.write(f"**File:** {result.get('file_name')}")
                    st.write(
                        f"**Chunks created:** "
                        f"{result.get('chunks_created')}"
                    )
                    st.write(
                        f"**Document ID:** "
                        f"{result.get('document_id')}"
                    )

                    st.rerun()

                except requests.RequestException as error:
                    st.error(f"Upload failed: {error}")

    st.divider()

    st.subheader("Indexed Documents")

    if st.button("Refresh Document List"):
        st.rerun()

    try:
        documents = list_documents()

        if not documents:
            st.info("No documents have been indexed yet.")

        for document in documents:
            document_id = document.get("document_id", "")
            file_name = document.get("file_name", "Unknown file")
            chunk_count = document.get("chunks", 0)

            with st.container(border=True):
                col1, col2 = st.columns([4, 1])

                with col1:
                    st.markdown(f"**📄 {file_name}**")
                    st.caption(f"Chunks: {chunk_count}")
                    st.caption(f"Document ID: {document_id}")

                with col2:
                    if st.button(
                        "Delete",
                        key=f"delete_{document_id}",
                    ):
                        try:
                            delete_document(document_id)
                            st.success(f"Deleted {file_name}")
                            st.rerun()

                        except requests.RequestException as error:
                            st.error(f"Deletion failed: {error}")

    except requests.RequestException as error:
        st.error(f"Unable to retrieve documents: {error}")
