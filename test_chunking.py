import re
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from test_pdf import load_and_verify_pdf

HEADING_PATTERN = re.compile(
    r"^(?:(?:F\d+(?:\.\d+)*\.?\s+[^\n]{2,100})|(?:\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80})|(?:[A-Z][A-Z\s\-]{4,60}))$"
)


def extract_sections_with_metadata(pdf_data: dict) -> list[Document]:
    """Groups PDF text and standard headings while tracking page numbers."""
    if not pdf_data["is_readable"]:
        raise ValueError(f"PDF '{pdf_data['filename']}' failed readability verification.")

    raw_sections = re.split(r"--- Page (\d+) ---\n", pdf_data["full_text"])

    section_docs = []
    current_section = "Introduction / Overview"
    current_lines = []
    start_page = 1
    current_page = 1

    for page_num_str, page_text in zip(raw_sections[1::2], raw_sections[2::2]):
        current_page = int(page_num_str)

        for line in page_text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue

            # Detect new section heading (ignores sentences ending in a period)
            if HEADING_PATTERN.match(stripped) and not stripped.endswith("."):
                if current_lines:
                    section_docs.append(
                        Document(
                            page_content="\n".join(current_lines),
                            metadata={
                                "source": pdf_data["filename"],
                                "section": current_section,
                                "start_page": start_page,
                                "end_page": current_page,
                            },
                        )
                    )
                current_section = stripped
                current_lines = [stripped]
                start_page = current_page
            else:
                current_lines.append(stripped)

    if current_lines:
        section_docs.append(
            Document(
                page_content="\n".join(current_lines),
                metadata={
                    "source": pdf_data["filename"],
                    "section": current_section,
                    "start_page": start_page,
                    "end_page": current_page,
                },
            )
        )

    return section_docs


def chunk_by_section(
    section_docs: list[Document], max_chunk_size: int = 1000, chunk_overlap: int = 150
) -> list[Document]:
    """Keeps short F-sections whole and sub-splits longer ones cleanly."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    final_chunks = splitter.split_documents(section_docs)

    for idx, chunk in enumerate(final_chunks):
        chunk.metadata["chunk_id"] = idx

    return final_chunks


if __name__ == "__main__":
    # 1. Load PDF via test_pdf.py
    pdf_data = load_and_verify_pdf("feature_engineering.pdf")

    # 2. Extract sections
    sections = extract_sections_with_metadata(pdf_data)
    print(f"\nDetected {len(sections)} sections:")
    for s in sections:
        print(f"  - [Pages {s.metadata['start_page']}-{s.metadata['end_page']}] {s.metadata['section']}")

    # 3. Generate final chunks
    chunks = chunk_by_section(sections, max_chunk_size=1000, chunk_overlap=150)

    print("\n" + "=" * 60)
    print(f"TOTAL CHUNKS GENERATED: {len(chunks)}")
    print("=" * 60)

    # 4. Inspect sample chunks and metadata
    for chunk in chunks[:4]:
        print(f"\n[Chunk #{chunk.metadata['chunk_id']}]")
        print(f"Metadata : {chunk.metadata}")
        print(f"Length   : {len(chunk.page_content)} chars")
        print(f"Preview  : {chunk.page_content[:220].replace(chr(10), ' ')}...")
        print("-" * 60)