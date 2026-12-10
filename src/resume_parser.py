
from pathlib import Path
import pymupdf

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
RESUME_FOLDER = BASE_DIR / "data" / "resumes"
PROCESSED_FOLDER = BASE_DIR / "data" / "processed"


def extract_resume_text(pdf_path):
    """Extract text from a PDF resume."""

    text = ""

    try:
        document = pymupdf.open(pdf_path)

        for page in document:
            text += page.get_text("text") + "\n"

        document.close()
        return text.strip()

    except Exception as error:
        print(f"Error reading {pdf_path.name}: {error}")
        return None


def process_resumes():
    """Process all PDF resumes in the resumes folder."""

    PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)

    pdf_files = list(RESUME_FOLDER.glob("*.pdf"))

    if not pdf_files:
        print("No PDF resumes found!")
        print(f"Please add a PDF to: {RESUME_FOLDER}")
        return

    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path.name}")

        extracted_text = extract_resume_text(pdf_path)

        if extracted_text is None:
            continue

        if not extracted_text:
            print("No text found. This PDF may require OCR.")
            continue

        output_path = PROCESSED_FOLDER / f"{pdf_path.stem}.txt"
        output_path.write_text(extracted_text, encoding="utf-8")

        print("Text extracted successfully!")
        print(f"Saved to: {output_path}")

        print("\n--- Extracted Resume Text (Preview) ---")
        print(extracted_text[:1000])


if __name__ == "__main__":
    print("INTELLIGENT RESUME SCREENING SYSTEM")
    print("----------------------------------")

    process_resumes()
