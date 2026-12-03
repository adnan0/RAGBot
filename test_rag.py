from rag import RAGPipeline


def display_response(result: dict) -> None:
    """Displays the generated answer alongside source documents and page numbers."""
    print("\n" + "=" * 70)
    print("ANSWER:")
    print("=" * 70)
    print(result["answer"])

    print("\n" + "-" * 70)
    print("SOURCE DOCUMENTS & PAGE NUMBERS:")
    print("-" * 70)

    source_docs = result.get("source_documents", [])
    if not source_docs:
        print("No source documents retrieved.")
        return

    for idx, doc in enumerate(source_docs, start=1):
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

        snippet = doc.page_content[:180].replace("\n", " ")

        print(f"{idx}. File    : {source} | {page_info} (Chunk #{chunk_id})")
        print(f"   Section : {section}")
        print(f"   Excerpt : {snippet}...")
        print()


def run_cli():
    """Runs an interactive terminal Q&A session using the RAG pipeline."""
    print("Initializing RAG pipeline (FAISS + Groq GPT-OSS)...")
    rag = RAGPipeline(model_name="openai/gpt-oss-120b", top_k=4)
    print("Ready! Ask any question about your document (type 'exit' to quit).\n")

    while True:
        user_question = input("\nEnter Your Question: ").strip()
        

        if user_question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        if not user_question:
            print("Please enter a valid question.\n")
            continue

        print("\nRetrieving context and generating answer...")
        result = rag.ask(user_question)
        display_response(result)


if __name__ == "__main__":
    run_cli()
