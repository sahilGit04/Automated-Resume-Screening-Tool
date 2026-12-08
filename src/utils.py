import os
from src.extractor import extract_text_from_pdf, extract_text_from_docx
from src.processor import clean_text

def load_resumes(folder):
    """Load supported resume files from a folder, skipping unreadable files."""
    names, texts = [], []

    if not os.path.exists(folder):
        raise FileNotFoundError(f"Folder not found: {folder}")

    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        try:
            if file.lower().endswith(".pdf"):
                text = extract_text_from_pdf(path)
            elif file.lower().endswith(".docx"):
                text = extract_text_from_docx(path)
            else:
                continue

            if not text or not text.strip():
                print(f"Skipping empty: {file}")
                continue

            names.append(file)
            texts.append(clean_text(text))

        except Exception as e:
            print(f"Skipping {file}: {e}")

    return names, texts
