import streamlit as st
from rag import RAGPipeline

# 1. Page Configuration
st.set_page_config(
    page_title="RAGBot",
    page_icon="🤖",
    layout="centered",
)

# 2. Title & Description
st.title("🤖 RAGBot")
st.markdown(
    "Ask questions about **feature_engineering.pdf**. Powered by a local **FAISS** "
    "vector store and **GPT-OSS** on **Groq**, with verified section and page citations."
)


# 3. Cache the RAGPipeline so it is initialized only once across reruns
@st.cache_resource(show_spinner="Loading FAISS knowledge base and embedding model...")
def load_rag_pipeline() -> RAGPipeline:
    return RAGPipeline(model_name="openai/gpt-oss-120b", top_k=4)


def render_sources(source_documents: list) -> None:
    """Renders retrieved source documents inside an expandable section."""
    if not source_documents:
        return

    with st.expander("📚 View Source Documents"):
        for idx, doc in enumerate(source_documents, start=1):
            meta = doc.metadata
            source = meta.get("source", "Unknown")
            section = meta.get("section", "General")
            start_page = meta.get("start_page", meta.get("page", "?"))
            end_page = meta.get("end_page", start_page)
            chunk_id = meta.get("chunk_id", "?")

            page_info = (
                f"Page {start_page}"
                if start_page == end_page
                else f"Pages {start_page}-{end_page}"
            )

            st.markdown(
                f"**Source {idx}:** `{source}` | **Section:** {section} | "
                f"**{page_info}** *(Chunk #{chunk_id})*"
            )
            st.caption(doc.page_content)
            if idx < len(source_documents):
                st.divider()


# Initialize pipeline once
try:
    rag = load_rag_pipeline()
except Exception as e:
    st.error(f"Failed to initialize RAGPipeline: {e}")
    st.stop()

# 4. Initialize Chat History in Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# 5. Display Existing Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("source_documents"):
            render_sources(message["source_documents"])

# 6. Chat Input & Response Generation
if prompt := st.chat_input("Ask a question about the document..."):
    # Display and store user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and display assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching document and generating answer..."):
            try:
                result = rag.ask(prompt)
                answer = result["answer"]
                source_docs = result.get("source_documents", [])

                st.markdown(answer)
                render_sources(source_docs)

                # Save assistant response + sources to session history
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "source_documents": source_docs,
                    }
                )
            except Exception as e:
                st.error(f"Error generating response: {e}")
