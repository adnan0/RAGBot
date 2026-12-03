from langchain_community.vectorstores import FAISS
from create_vectorstore import load_local_vectorstore


def create_retriever(vectorstore: FAISS, top_k: int = 3):
    """Configures a FAISS retriever returning the top_k most relevant chunks."""
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )


def retrieve_and_display(vectorstore: FAISS, question: str, top_k: int = 3):
    """Retrieves relevant chunks for a question and prints content + source metadata."""
    retriever = create_retriever(vectorstore, top_k=top_k)
    retrieved_docs = retriever.invoke(question)

    print("\n" + "=" * 70)
    print(f"QUESTION : {question}")
    print(f"TOP K    : {top_k} chunks retrieved")
    print("=" * 70)

    if not retrieved_docs:
        print("No relevant chunks found.")
        return retrieved_docs

    for rank, doc in enumerate(retrieved_docs, start=1):
        meta = doc.metadata
        source = meta.get("source", "Unknown")
        section = meta.get("section", "N/A")
        start_page = meta.get("start_page", meta.get("page", "?"))
        end_page = meta.get("end_page", start_page)
        chunk_id = meta.get("chunk_id", "?")

        page_info = (
            f"Page {start_page}"
            if start_page == end_page
            else f"Pages {start_page}-{end_page}"
        )

        print(f"\n--- Result #{rank} [Chunk #{chunk_id}] ---")
        print(f"Source  : {source} | {page_info}")
        print(f"Section : {section}")
        print(f"Content :\n{doc.page_content}")
        print("-" * 70)

    return retrieved_docs


if __name__ == "__main__":
    # 1. Load the saved FAISS database & compatible embedding model
    db = load_local_vectorstore()

    # 2. Sample questions to test retrieval quality
    sample_questions = [
        "What is feature engineering?",
        "Why is feature engineering important?",
        "What are the different types of feature engineering?",
    ]

    print("\nSuggested test questions:")
    for idx, q in enumerate(sample_questions, start=1):
        print(f"  {idx}. {q}")

    # 3. Experiment with the number of retrieved chunks (k)
    k_input = input("\nEnter number of chunks to retrieve (k) [default=3]: ").strip()
    top_k = int(k_input) if k_input.isdigit() and int(k_input) > 0 else 3

    # 4. Interactive terminal loop
    while True:
        user_input = input("\nEnter your question (or type 'exit' to quit): ").strip()

        if user_input.lower() in {"exit", "quit", "q"}:
            print("Exiting retrieval test.")
            break

        if not user_input:
            continue

        # Allow typing '1', '2', or '3' as a shortcut for the sample questions
        if user_input in {"1", "2", "3"}:
            question = sample_questions[int(user_input) - 1]
        else:
            question = user_input

        retrieve_and_display(db, question, top_k=top_k)
