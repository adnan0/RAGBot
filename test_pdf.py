from pathlib import Path
from pypdf import PdfReader

# Resolves to the directory containing pdf_loader.py
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

def load_and_verify_pdf(filename: str, sample_chars: int = 500) -> dict:
    """Loads a PDF, extracts text, and verifies extraction quality."""
    pdf_path = DATA_DIR / filename

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    reader = PdfReader(pdf_path)

    # Check for password encryption
    if reader.is_encrypted:
        raise ValueError(f"'{filename}' is encrypted and requires a password.")

    num_pages = len(reader.pages)
    pages_text = []
    empty_pages = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        cleaned_text = text.strip()

        if cleaned_text:
            pages_text.append(f"--- Page {page_num} ---\n{cleaned_text}")
        else:
            empty_pages.append(page_num)

    full_text = "\n\n".join(pages_text)
    total_chars = len(full_text)

    # Verification logic
    is_readable = total_chars > 0 and len(empty_pages) < num_pages

    # Print verification summary
    print("=" * 50)
    print(f"FILE: {pdf_path.name}")
    print(f"TOTAL PAGES: {num_pages}")
    print(f"EXTRACTED CHARACTERS: {total_chars:,}")
    print(f"EMPTY / UNREADABLE PAGES: {empty_pages if empty_pages else 'None'}")
    print(f"VERIFICATION STATUS: {'PASSED' if is_readable else 'FAILED (Likely scanned/image PDF)'}")
    print("=" * 50)
    print("\n--- Full EXTRACTED TEXT ---")
    print(f"Full Text : {full_text}")
    print("-" * 50)

    return {
        "filename": pdf_path.name,
        "num_pages": num_pages,
        "full_text": full_text,
        "is_readable": is_readable,
        "empty_pages": empty_pages,
    }

if __name__ == "__main__":
    pdfFileData = load_and_verify_pdf("feature_engineering.pdf")
