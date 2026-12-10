
from pathlib import Path
import re
import json

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_FOLDER = BASE_DIR / "data" / "processed"
OUTPUT_FOLDER = BASE_DIR / "data" / "processed"

# Skills database
SKILLS = [
    "Python", "Java", "JavaScript", "C++", "SQL",
    "Machine Learning", "Deep Learning",
    "Scikit-learn", "TensorFlow", "PyTorch",
    "NLP", "OpenCV", "LangChain", "RAG",
    "FAISS", "React.js", "Node.js",
    "FastAPI", "Flask", "Django",
    "MongoDB", "MySQL", "AWS",
    "Docker", "Git", "HTML", "CSS",
    "Generative AI", "Prompt Engineering",
    "HuggingFace", "Pandas", "NumPy"
]


def extract_email(text):
    emails = re.findall(
        r'[\w.+-]+@[\w-]+\.[\w.-]+',
        text
    )
    return emails[0] if emails else None


def extract_phone(text):
    phones = re.findall(
        r'(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)',
        text
    )
    return phones[0] if phones else None


def extract_skills(text):
    found_skills = []

    for skill in SKILLS:
        pattern = r'(?<!\w)' + re.escape(skill) + r'(?!\w)'

        if re.search(pattern, text, re.IGNORECASE):
            found_skills.append(skill)

    return found_skills


def process_resume(file_path):

    text = file_path.read_text(encoding="utf-8")

    resume_data = {
        "resume_file": file_path.name,
        "email": extract_email(text),
        "phone": extract_phone(text),
        "skills": extract_skills(text)
    }

    return resume_data


def main():

    txt_files = list(PROCESSED_FOLDER.glob("*.txt"))

    if not txt_files:
        print("No processed resume text files found!")
        return

    for file_path in txt_files:

        print(f"\nAnalyzing: {file_path.name}")

        resume_data = process_resume(file_path)

        output_file = OUTPUT_FOLDER / f"{file_path.stem}_data.json"

        output_file.write_text(
            json.dumps(resume_data, indent=4),
            encoding="utf-8"
        )

        print("\nExtracted Information:")
        print(json.dumps(resume_data, indent=4))

        print(f"\nSaved JSON file: {output_file}")


if __name__ == "__main__":
    main()
