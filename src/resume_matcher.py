
from pathlib import Path
import json
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_FOLDER = BASE_DIR / "data" / "processed"
JOB_DESCRIPTION_FILE = (
    BASE_DIR / "data" / "job_descriptions" / "ai_ml_engineer.txt"
)

# Skills taken from the actual job description
REQUIRED_SKILLS = {
    "Python": ["python"],
    "Machine Learning": ["machine learning"],
    "Deep Learning": ["deep learning"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "TensorFlow or PyTorch": ["tensorflow", "pytorch"],
    "Generative AI": ["generative ai"],
    "Large Language Models": ["large language models", "llm", "llms"],
    "LangChain": ["langchain"],
    "RAG": ["rag", "retrieval-augmented generation"],
    "Prompt Engineering": ["prompt engineering"],
    "FastAPI or Flask": ["fastapi", "flask"],
    "SQL": ["sql"],
    "MongoDB": ["mongodb"],
    "Git and GitHub": ["git", "github"],
    "AWS or Cloud": ["aws", "cloud"],
}

PREFERRED_SKILLS = {
    "React.js": ["react.js", "react"],
    "JavaScript": ["javascript"],
    "OpenCV": ["opencv"],
    "HuggingFace": ["huggingface", "hugging face"],
    "Docker": ["docker"],
    "NLP": ["natural language processing", "nlp"],
}


def read_file(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    return file_path.read_text(encoding="utf-8")


def contains_skill(text, keywords):
    text = text.lower()

    for keyword in keywords:
        pattern = r"(?<!\w)" + re.escape(keyword.lower()) + r"(?!\w)"

        if re.search(pattern, text):
            return True

    return False


def calculate_similarity(resume_text, job_description):
    documents = [resume_text, job_description]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    tfidf_matrix = vectorizer.fit_transform(documents)

    similarity = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:2]
    )[0][0]

    return round(similarity * 100, 2)


def analyze_skills(resume_text, skill_dictionary):
    matched = []
    missing = []

    for skill, keywords in skill_dictionary.items():
        if contains_skill(resume_text, keywords):
            matched.append(skill)
        else:
            missing.append(skill)

    total = len(skill_dictionary)
    percentage = round((len(matched) / total) * 100, 2) if total else 0

    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "total_skills": total,
        "matched_count": len(matched),
        "match_percentage": percentage
    }


def main():
    print("\nINTELLIGENT RESUME SCREENING SYSTEM")
    print("-----------------------------------")

    resume_files = sorted(PROCESSED_FOLDER.glob("*.txt"))

    if not resume_files:
        print("No processed resumes found!")
        return

    print("\nAVAILABLE RESUMES")
    print("-----------------")

    for index, file in enumerate(resume_files, start=1):
        print(f"{index}. {file.name}")

    try:
        choice = int(input("\nSelect resume number: "))

        if choice < 1 or choice > len(resume_files):
            print("Invalid selection!")
            return

    except ValueError:
        print("Please enter a valid number!")
        return

    selected_resume = resume_files[choice - 1]

    resume_text = read_file(selected_resume)
    job_description = read_file(JOB_DESCRIPTION_FILE)

    print(f"\nAnalyzing: {selected_resume.name}")

    similarity_score = calculate_similarity(
        resume_text,
        job_description
    )

    required_result = analyze_skills(
        resume_text,
        REQUIRED_SKILLS
    )

    preferred_result = analyze_skills(
        resume_text,
        PREFERRED_SKILLS
    )

    result = {
        "resume_file": selected_resume.name,
        "job_description": JOB_DESCRIPTION_FILE.name,
        "text_similarity_percentage": similarity_score,
        "required_skills": required_result,
        "preferred_skills": preferred_result
    }

    print("\nRESUME MATCHING RESULT")
    print("----------------------")
    print(json.dumps(result, indent=4))

    output_file = PROCESSED_FOLDER / (
        f"{selected_resume.stem}_match_result.json"
    )

    output_file.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8"
    )

    print(f"\nResult saved to: {output_file}")


if __name__ == "__main__":
    main()
