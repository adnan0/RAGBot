from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from test_pdf import load_and_verify_pdf
from test_chunking import extract_sections_with_metadata, chunk_by_section

BASE_DIR = Path(__file__).resolve().parent
INDEX_DIR = BASE_DIR / "faiss_index"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Initializes the local HuggingFace sentence-transformer embedding model."""
    print(f"Loading embedding model: {MODEL_NAME}...")
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"}, 
        encode_kwargs={"normalize_embeddings": True},
    )


def build_and_save_vectorstore(pdf_filename: str = "feature_engineering.pdf") -> FAISS:
    """Loads PDF, generates section-aware chunks, creates FAISS index, and saves locally."""
    # 1. Load & verify PDF (from test_pdf.py)
    pdf_data = load_and_verify_pdf(pdf_filename)

    # 2. Split into section-aware chunks (from test_chunking.py)
    sections = extract_sections_with_metadata(pdf_data)
    chunks = chunk_by_section(sections, max_chunk_size=1000, chunk_overlap=150)
    print(f"\nPrepared {len(chunks)} chunks for embedding.")

    # 3. Initialize embedding model & generate FAISS vector store
    embeddings = get_embedding_model()
    print("Generating embeddings and building FAISS index...")
    vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)

    # 4. Save locally to faiss_index/ (creates index.faiss and index.pkl)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(INDEX_DIR))
    print(f"Vector database saved successfully to: {INDEX_DIR}")

    return vectorstore


def load_local_vectorstore() -> FAISS:
    """Loads an existing FAISS vector database from disk for fast querying."""
    if not (INDEX_DIR / "index.faiss").exists():
        raise FileNotFoundError(
            f"FAISS index not found at {INDEX_DIR}. Run create_vectorstore.py first."
        )

    embeddings = get_embedding_model()
    # allow_dangerous_deserialization=True is required by LangChain to load your local index.pkl
    return FAISS.load_local(
        str(INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )

def verify_vectorstore() -> bool:
    """Verifies that the FAISS database exists, loads properly, and matches embedding dimensions."""
    print("\n" + "=" * 60)
    print("STEP 10: VERIFYING VECTOR DATABASE (CHECKPOINT 4)")
    print("=" * 60)

    # 1. Confirm FAISS directory & both required files exist
    faiss_file = INDEX_DIR / "index.faiss"
    pkl_file = INDEX_DIR / "index.pkl"

    if not INDEX_DIR.exists() or not faiss_file.exists() or not pkl_file.exists():
        print("[FAILED] Missing index.faiss or index.pkl in faiss_index/.")
        return False

    print(f"[PASSED] Directory exists: {INDEX_DIR}")
    print(f"[PASSED] index.faiss found ({faiss_file.stat().st_size:,} bytes)")
    print(f"[PASSED] index.pkl   found ({pkl_file.stat().st_size:,} bytes)")

    # 2. Confirm database loads cleanly with the exact same embedding model
    db = load_local_vectorstore()
    total_vectors = db.index.ntotal
    index_dimension = db.index.d

    if total_vectors == 0:
        print("[FAILED] FAISS index loaded, but contains 0 vectors.")
        return False

    print(f"[PASSED] Database loaded successfully | Total stored chunks: {total_vectors}")

    # 3. Confirm embedding model compatibility (dimension match check)
    # sentence-transformers/all-MiniLM-L6-v2 outputs 384-dimensional vectors
    test_query = "feature engineering"
    query_vector = db.embeddings.embed_query(test_query)
    query_dimension = len(query_vector)

    if index_dimension != query_dimension:
        print(
            f"[FAILED] Dimension mismatch! Index expects {index_dimension}d, "
            f"but retrieval model produced {query_dimension}d."
        )
        return False

    print(
        f"[PASSED] Embedding compatibility verified | Model: {MODEL_NAME} "
        f"(Dimension: {index_dimension}d == {query_dimension}d)"
    )

    # 4. Run a live retrieval sanity check with similarity scores
    results_with_scores = db.similarity_search_with_score(test_query, k=2)
    print("\n--- SAMPLE RETRIEVAL SANITY CHECK ---")
    for rank, (doc, score) in enumerate(results_with_scores, start=1):
        print(
            f"  Rank #{rank} | L2 Distance: {score:.4f} | "
            f"Section: {doc.metadata.get('section')} "
            f"(Pages {doc.metadata.get('start_page')}-{doc.metadata.get('end_page')})"
        )

    print("\n" + "=" * 60)
    print("CHECKPOINT 4 COMPLETE: Persistent vector database is ready!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    # Build and save the index once
    build_and_save_vectorstore("feature_engineering.pdf")

    # Verify the saved files and test a sample similarity search
    print("\n--- VERIFYING SAVED FILES ---")
    for file_name in ["index.faiss", "index.pkl"]:
        file_path = INDEX_DIR / file_name
        print(f"  {file_name}: {'EXISTS' if file_path.exists() else 'MISSING'} ({file_path.stat().st_size:,} bytes)")

    print("\n--- TESTING LOCAL RETRIEVAL ---")
    db = load_local_vectorstore()
    results = db.similarity_search("What feature engineering techniques are explained?", k=2)
    for i, doc in enumerate(results, start=1):
        print(f"\nResult #{i} | Section: {doc.metadata.get('section')} (Pages {doc.metadata.get('start_page')}-{doc.metadata.get('end_page')})")
        print(f"Snippet: {doc.page_content[:200].replace(chr(10), ' ')}...")

    # Run Step 10 verification
    verify_vectorstore()
