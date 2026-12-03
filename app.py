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
    "Ask questions and follow-ups about **feature_engineering.pdf**. Powered by a local "
    "**FAISS** vector store and **GPT-OSS** on **Groq**, with section and page citations."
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


def build_conversation_history(messages: list[dict]) -> list[dict]:
    """Extracts clean role/content pairs from session state for the RAG pipeline."""
    return [
        {"role": msg["role"], "content": msg["content"]}
        for msg in messages
        if msg.get("role") in {"user", "assistant"} and msg.get("content")
    ]


# Initialize pipeline once
try:
    rag = load_rag_pipeline()
except Exception as e:
    st.error(f"Failed to initialize RAGPipeline: {e}")
    st.stop()

# Sidebar option to reset conversation memory
with st.sidebar:
    st.header("Conversation Controls")
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# 4. Initialize Message History in Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# 5. Display Previous Messages on Every Rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("source_documents"):
            render_sources(message["source_documents"])

# 6. Accept New User Question & Generate Context-Aware Response
if prompt := st.chat_input("Ask a question or follow-up about the document..."):
    # Build clean prior conversation history BEFORE appending the current prompt
    prior_history = build_conversation_history(st.session_state.messages)

    # Display and store the current user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and display assistant response using both prompt and prior_history
    with st.chat_message("assistant"):
        with st.spinner("Thinking and searching document..."):
            try:
                result = rag.ask(prompt, chat_history=prior_history)
                answer = result["answer"]
                source_docs = result.get("source_documents", [])

                st.markdown(answer)
                render_sources(source_docs)

                # Store assistant response and retrieved sources in session state
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "source_documents": source_docs,
                    }
                )
            except Exception as e:
                st.error(f"Error generating response: {e}")
