import os
from dotenv import load_dotenv
from groq import Groq
from langchain_core.documents import Document
from create_vectorstore import load_local_vectorstore
from test_retrieval import create_retriever

load_dotenv()

SYSTEM_PROMPT = (
    "You are a helpful technical assistant. Answer the user's question using only "
    "the retrieved document context provided. If the answer is not present in the "
    "context, state that you cannot find the answer in the provided document."
)


class RAGPipeline:
    """Reusable Retrieval-Augmented Generation pipeline powered by FAISS and Groq GPT-OSS with conversation memory."""

    def __init__(
        self,
        model_name: str = "openai/gpt-oss-120b",
        top_k: int = 4,
        reasoning_effort: str = "medium",
        temperature: float = 0.2,
    ):
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")

        # 1. Load existing FAISS database & compatible embedding model
        self.vectorstore = load_local_vectorstore()

        # 2. Reuse create_retriever from test_retrieval.py
        self.top_k = top_k
        self.retriever = create_retriever(self.vectorstore, top_k=self.top_k)

        # 3. Initialize Groq client & GPT-OSS settings
        self.client = Groq(api_key=api_key)
        self.model_name = model_name
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature

    def _build_retrieval_query(self, question: str, chat_history: list[dict] | None) -> str:
        """Combines recent user turns with the current question so follow-ups retrieve accurately."""
        if not chat_history:
            return question

        recent_user_turns = [
            msg["content"]
            for msg in chat_history[-4:]
            if msg.get("role") == "user" and msg.get("content")
        ]
        if not recent_user_turns:
            return question

        history_context = " | ".join(recent_user_turns[-2:])
        return f"Previous context: {history_context} | Current question: {question}"

    def _format_context(self, docs: list[Document]) -> str:
        """Formats retrieved chunks with their section and page metadata for the LLM."""
        formatted_blocks = []
        for idx, doc in enumerate(docs, start=1):
            meta = doc.metadata
            source = meta.get("source", "Unknown")
            section = meta.get("section", "General")
            start_page = meta.get("start_page", meta.get("page", "?"))
            end_page = meta.get("end_page", start_page)
            page_label = (
                f"Page {start_page}"
                if start_page == end_page
                else f"Pages {start_page}-{end_page}"
            )

            block = (
                f"[Source {idx} | File: {source} | Section: {section} | {page_label}]\n"
                f"{doc.page_content}"
            )
            formatted_blocks.append(block)

        return "\n\n---\n\n".join(formatted_blocks)

    def ask(self, question: str, chat_history: list[dict] | None = None) -> dict:
        """Retrieves context using question + history, queries GPT-OSS, and returns answer + sources."""
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        # 1. Build a history-aware search query and retrieve relevant chunks
        search_query = self._build_retrieval_query(question, chat_history)
        retrieved_docs = self.retriever.invoke(search_query)

        if not retrieved_docs:
            return {
                "question": question,
                "answer": "I cannot find the answer to that question in the provided document.",
                "reasoning": None,
                "sources": [],
                "source_documents": [],
            }

        # 2. Construct the messages payload including sanitized conversation history
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        if chat_history:
            # Keep last 6 turns (3 exchanges) and pass ONLY 'role' and 'content'
            for msg in chat_history[-6:]:
                if msg.get("role") in {"user", "assistant"} and msg.get("content"):
                    messages.append(
                        {
                            "role": msg["role"],
                            "content": msg["content"],
                        }
                    )

        # 3. Attach retrieved document context + current question as the final user message
        context_text = self._format_context(retrieved_docs)
        user_prompt = (
            f"Retrieved Document Context:\n"
            f"===========================\n"
            f"{context_text}\n"
            f"===========================\n\n"
            f"Current Question: {question}"
        )
        messages.append({"role": "user", "content": user_prompt})

        # 4. Call GPT-OSS via Groq
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            reasoning_effort=self.reasoning_effort,
            temperature=self.temperature,
        )

        message = response.choices[0].message

        # 5. Extract clean source references while preserving full Document objects
        sources_summary = []
        for doc in retrieved_docs:
            meta = doc.metadata
            start_page = meta.get("start_page", meta.get("page", "?"))
            end_page = meta.get("end_page", start_page)
            sources_summary.append(
                {
                    "source": meta.get("source"),
                    "section": meta.get("section"),
                    "pages": f"{start_page}" if start_page == end_page else f"{start_page}-{end_page}",
                    "chunk_id": meta.get("chunk_id"),
                }
            )

        return {
            "question": question,
            "answer": message.content,
            "reasoning": getattr(message, "reasoning", None),
            "sources": sources_summary,
            "source_documents": retrieved_docs,
        }


if __name__ == "__main__":
    rag = RAGPipeline(model_name="openai/gpt-oss-120b", top_k=4)
    history = []

    print("Multi-Turn RAG Ready! Type 'exit' to quit.\n")
    while True:
        user_q = input("You: ").strip()
        if user_q.lower() in {"exit", "quit", "q"}:
            break
        if not user_q:
            continue

        res = rag.ask(user_q, chat_history=history)
        print(f"\nAssistant: {res['answer']}\n")

        # Update conversation history
        history.append({"role": "user", "content": user_q})
        history.append({"role": "assistant", "content": res["answer"]})