
from pathlib import Path
import json
import re

from google import genai
import fitz
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

JOB_FILE = (
    BASE_DIR
    / "data"
    / "job_descriptions"
    / "ai_ml_engineer.txt"
)

st.set_page_config(
    page_title="ResumeIQ | Intelligent Resume Screening",
    page_icon="📄",
    layout="wide"
)


# =========================================================
# 2. SKILL DATABASE
# =========================================================

REQUIRED_SKILLS = {
    "Python": ["python"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "TensorFlow or PyTorch": ["tensorflow", "pytorch"],
    "Generative AI": ["generative ai"],
    "Large Language Models": [
        "large language models",
        "llm",
        "llms"
    ],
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
    "NLP": ["nlp", "natural language processing"],
}


# =========================================================
# 3. SCORING WEIGHTS
# =========================================================

REQUIRED_WEIGHT = 50
SIMILARITY_WEIGHT = 30
PREFERRED_WEIGHT = 20

# Gemini model that was used in the successful connection test.
GEMINI_MODEL = "gemini-3.5-flash-lite"


def get_gemini_client():
    """Load the API key from Streamlit secrets and create a Gemini client."""
    try:
        api_key = st.secrets["gemini"]["api_key"]
    except Exception as error:
        raise RuntimeError(
            "Gemini API key was not found. Check .streamlit/secrets.toml."
        ) from error

    if not api_key or api_key == "YOUR_API_KEY_HERE":
        raise RuntimeError("Add your real Gemini API key to Streamlit secrets.")

    return genai.Client(api_key=api_key)


def analyze_with_gemini(resume_text, job_description):
    """Ask Gemini for evidence-based, structured resume-to-job analysis."""
    client = get_gemini_client()

    prompt = f"""
You are an assistant for human-led resume screening. Evaluate relevance to the
job description using only evidence present in the resume. Do not infer protected
characteristics, age, gender, religion, caste, ethnicity, disability, or other
sensitive traits. Do not invent experience or skills. If evidence is unclear,
say so. This is decision support, not a hiring decision.

Return ONLY valid JSON with exactly these keys:
{{
  "semantic_match_score": integer from 0 to 100,
  "summary": short string,
  "strengths": array of up to 5 short strings,
  "skill_gaps": array of up to 5 short strings,
  "relevant_evidence": array of up to 5 short strings,
  "recommendations": array of up to 4 short strings
}}

The semantic_match_score measures relevance of demonstrated skills and experience
to the job description, not candidate worth or probability of being hired.
Do not treat missing keywords as proof that a candidate lacks a skill.

JOB DESCRIPTION:
{job_description[:12000]}

RESUME TEXT:
{resume_text[:18000]}
"""
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "temperature": 0.2,
        },
    )

    raw = response.text or ""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RuntimeError("Gemini returned an unreadable analysis. Please try again.") from error

    score = max(0, min(100, int(data.get("semantic_match_score", 0))))
    return {
        "semantic_match_score": score,
        "summary": str(data.get("summary", "No summary returned.")),
        "strengths": [str(x) for x in data.get("strengths", [])][:5],
        "skill_gaps": [str(x) for x in data.get("skill_gaps", [])][:5],
        "relevant_evidence": [str(x) for x in data.get("relevant_evidence", [])][:5],
        "recommendations": [str(x) for x in data.get("recommendations", [])][:4],
        "model": GEMINI_MODEL,
        "status": "success",
    }


# =========================================================
# 4. LOAD JOB DESCRIPTION
# =========================================================

def load_job_description():

    if JOB_FILE.exists():
        return JOB_FILE.read_text(encoding="utf-8")

    return ""


# =========================================================
# 5. PDF TEXT EXTRACTION
# =========================================================

def extract_pdf_text(pdf_bytes):

    text = ""

    try:

        with fitz.open(
            stream=pdf_bytes,
            filetype="pdf"
        ) as document:

            for page in document:
                text += page.get_text() + "\n"

    except Exception as error:

        raise ValueError(
            f"Unable to read PDF: {error}"
        )

    if not text.strip():

        raise ValueError(
            "No readable text found. "
            "This may be a scanned PDF."
        )

    return text


# =========================================================
# 6. EXTRACT CANDIDATE INFORMATION
# =========================================================

def extract_candidate_information(text):

    email_pattern = (
        r"\b[A-Za-z0-9._%+-]+"
        r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    )

    phone_pattern = (
        r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?"
        r"(?:\d[\s.-]?){9,12}\d(?!\w)"
    )

    email_match = re.search(
        email_pattern,
        text
    )

    phone_match = re.search(
        phone_pattern,
        text
    )

    return {
        "email": (
            email_match.group(0)
            if email_match else "Not found"
        ),

        "phone": (
            phone_match.group(0)
            if phone_match else "Not found"
        )
    }


# =========================================================
# 7. EDUCATION EXTRACTION
# =========================================================

def extract_education(text):

    education_keywords = [
        "Bachelor of Technology",
        "Bachelor of Engineering",
        "Bachelor of Science",
        "Bachelor of Computer Applications",
        "Bachelor of Business Administration",
        "Bachelor of Commerce",
        "Master of Technology",
        "Master of Engineering",
        "Master of Science",
        "Master of Computer Applications",
        "Master of Business Administration",
        "Ph.D",
        "B.Tech",
        "B.E.",
        "B.Sc",
        "BCA",
        "BBA",
        "B.Com",
        "M.Tech",
        "M.E.",
        "M.Sc",
        "MCA",
        "MBA",
        "Diploma"
    ]

    education_found = []

    for keyword in education_keywords:

        pattern = re.compile(
            r"(?<!\w)"
            + re.escape(keyword)
            + r"(?!\w)",
            re.IGNORECASE
        )

        if pattern.search(text):

            education_found.append(keyword)

    return education_found


# =========================================================
# 8. EXPERIENCE EXTRACTION
# =========================================================

def extract_experience(text):

    experience_patterns = [
        r"(\d+(?:\.\d+)?)\+?\s*years?\s+of\s+experience",

        r"(\d+(?:\.\d+)?)\+?\s*years?\s+experience",

        r"experience\s+of\s+(\d+(?:\.\d+)?)\+?\s*years?"
    ]

    experience_values = []

    for pattern in experience_patterns:

        matches = re.findall(
            pattern,
            text,
            re.IGNORECASE
        )

        for match in matches:

            try:

                experience_values.append(
                    float(match)
                )

            except ValueError:
                pass

    if experience_values:

        return max(experience_values)

    return None


# =========================================================
# 9. PROJECT EXTRACTION
# =========================================================

def extract_projects(text):

    lines = text.splitlines()

    project_lines = []

    inside_projects = False

    project_heading = re.compile(
        r"^\s*(academic\s+projects|"
        r"personal\s+projects|"
        r"key\s+projects|"
        r"projects|"
        r"project\s+experience)\s*:?\s*$",
        re.IGNORECASE
    )

    other_heading = re.compile(
        r"^\s*(education|experience|"
        r"work\s+experience|skills|"
        r"technical\s+skills|certifications|"
        r"achievements|internships|"
        r"contact|summary|objective|"
        r"professional\s+summary)\s*:?\s*$",
        re.IGNORECASE
    )

    for line in lines:

        cleaned_line = line.strip()

        if not cleaned_line:
            continue

        if project_heading.match(cleaned_line):

            inside_projects = True
            continue

        if other_heading.match(cleaned_line):

            inside_projects = False
            continue

        if inside_projects:

            project_lines.append(cleaned_line)

    return project_lines[:15]


# =========================================================
# 10. COMPLETE CANDIDATE PROFILE
# =========================================================

def analyze_candidate_profile(text):

    return {
        "education": extract_education(text),

        "experience_years": extract_experience(text),

        "projects": extract_projects(text)
    }


# =========================================================
# 11. SKILL DETECTION
# =========================================================

def contains_skill(text, alternatives):

    text = text.lower()

    for skill in alternatives:

        pattern = (
            r"(?<!\w)"
            + re.escape(skill.lower())
            + r"(?!\w)"
        )

        if re.search(pattern, text):

            return True

    return False


# =========================================================
# 12. SKILL ANALYSIS
# =========================================================

def analyze_skills(resume_text, skill_dictionary):

    matched_skills = []
    missing_skills = []

    for skill, alternatives in skill_dictionary.items():

        if contains_skill(resume_text, alternatives):

            matched_skills.append(skill)

        else:

            missing_skills.append(skill)

    total_skills = len(skill_dictionary)

    matched_count = len(matched_skills)

    percentage = (
        matched_count / total_skills * 100
        if total_skills else 0
    )

    return {
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "total_skills": total_skills,
        "matched_count": matched_count,
        "match_percentage": round(percentage, 2)
    }


# =========================================================
# 13. TEXT SIMILARITY
# =========================================================

def calculate_similarity(resume_text, job_description):

    if not resume_text.strip():
        return 0.0

    if not job_description.strip():
        return 0.0

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    try:

        vectors = vectorizer.fit_transform([
            resume_text,
            job_description
        ])

        score = cosine_similarity(
            vectors[0:1],
            vectors[1:2]
        )[0][0]

        return round(float(score) * 100, 2)

    except ValueError:

        return 0.0


# =========================================================
# 14. OVERALL CANDIDATE SCORE
# =========================================================

def calculate_overall_score(
    required_percentage,
    similarity_percentage,
    preferred_percentage
):

    score = (
        required_percentage * REQUIRED_WEIGHT / 100
        +
        similarity_percentage * SIMILARITY_WEIGHT / 100
        +
        preferred_percentage * PREFERRED_WEIGHT / 100
    )

    return round(score, 2)


# =========================================================
# 15. CANDIDATE RECOMMENDATION
# =========================================================

def get_candidate_status(score):

    if score >= 75:

        return "Strong Match"

    elif score >= 50:

        return "Needs Review"

    else:

        return "Low Match"


# =========================================================
# 16. ANALYZE ONE RESUME
# =========================================================

def analyze_resume(pdf_file, job_description, use_gemini=True):

    resume_text = extract_pdf_text(
        pdf_file.getvalue()
    )

    candidate_info = extract_candidate_information(
        resume_text
    )

    profile_analysis = analyze_candidate_profile(
        resume_text
    )

    required_results = analyze_skills(
        resume_text,
        REQUIRED_SKILLS
    )

    preferred_results = analyze_skills(
        resume_text,
        PREFERRED_SKILLS
    )

    similarity = calculate_similarity(
        resume_text,
        job_description
    )

    ai_analysis = None
    final_similarity = similarity
    if use_gemini:
        try:
            ai_analysis = analyze_with_gemini(resume_text, job_description)
            # Blend semantic understanding with the existing transparent TF-IDF score.
            final_similarity = round((similarity * 0.35) +
                                     (ai_analysis["semantic_match_score"] * 0.65), 2)
        except Exception as error:
            ai_analysis = {
                "status": "unavailable",
                "error": str(error),
                "semantic_match_score": None,
                "summary": "AI analysis could not be completed. The existing TF-IDF score is shown instead.",
                "strengths": [],
                "skill_gaps": [],
                "relevant_evidence": [],
                "recommendations": [],
                "model": GEMINI_MODEL,
            }

    overall_score = calculate_overall_score(
        required_results["match_percentage"],
        final_similarity,
        preferred_results["match_percentage"]
    )

    candidate_status = get_candidate_status(
        overall_score
    )

    return {

        "resume_file": pdf_file.name,

        "candidate_information": candidate_info,

        "profile_analysis": profile_analysis,

        "overall_score": overall_score,

        "candidate_status": candidate_status,

        "text_similarity_percentage": similarity,

        "semantic_similarity_percentage": (
            ai_analysis["semantic_match_score"]
            if ai_analysis and ai_analysis.get("status") == "success"
            else None
        ),

        "scoring_similarity_percentage": final_similarity,

        "ai_analysis": ai_analysis,

        "required_skills": required_results,

        "preferred_skills": preferred_results
    }


# =========================================================
# 17. ANALYZE MULTIPLE RESUMES
# =========================================================

def analyze_multiple_resumes(
    uploaded_files,
    job_description,
    use_gemini=True
):

    results = []
    errors = []

    for uploaded_file in uploaded_files:

        try:

            result = analyze_resume(
                uploaded_file,
                job_description,
                use_gemini=use_gemini
            )

            results.append(result)

        except Exception as error:

            errors.append({

                "resume_file": uploaded_file.name,

                "error": str(error)

            })

    results.sort(
        key=lambda item: item["overall_score"],
        reverse=True
    )

    for rank, candidate in enumerate(
        results,
        start=1
    ):

        candidate["rank"] = rank

    return results, errors


# =========================================================
# 18. CREATE CANDIDATE COMPARISON TABLE
# =========================================================

def create_candidate_dataframe(results):

    rows = []

    for candidate in results:

        profile = candidate["profile_analysis"]

        rows.append({

            "Rank": candidate["rank"],

            "Candidate": candidate["resume_file"],

            "Email": candidate[
                "candidate_information"
            ]["email"],

            "Education": ", ".join(
                profile["education"]
            ) or "Not found",

            "Experience": (
                f"{profile['experience_years']} years"
                if profile["experience_years"] is not None
                else "Not found"
            ),

            "Overall Score": candidate["overall_score"],

            "Required Skills": (
                candidate["required_skills"]
                ["match_percentage"]
            ),

            "Text Similarity": (
                candidate["text_similarity_percentage"]
            ),

            "Semantic Match": (
                candidate.get("semantic_similarity_percentage")
                if candidate.get("semantic_similarity_percentage") is not None
                else "Unavailable"
            ),

            "Preferred Skills": (
                candidate["preferred_skills"]
                ["match_percentage"]
            ),

            "Status": candidate["candidate_status"]

        })

    return pd.DataFrame(rows)


# =========================================================
# 19. SESSION STATE AND RESUMEIQ DESIGN
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "home"
if "results" not in st.session_state:
    st.session_state.results = []
if "errors" not in st.session_state:
    st.session_state.errors = []
if "job_description" not in st.session_state:
    st.session_state.job_description = load_job_description()
if "selected_candidate" not in st.session_state:
    st.session_state.selected_candidate = 0

st.markdown(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root {
  --ink: #111214;
  --ink-soft: #191b1f;
  --panel: #202227;
  --panel-raised: #26292f;
  --gold: #e8b82e;
  --gold-soft: #f2d477;
  --paper: #f5f2e9;
  --white: #f8f7f2;
  --muted: #aaa9a2;
  --line: rgba(232,184,46,.24);
  --radius: 16px;
}
html, body, [class*="css"] { font-family: 'DM Sans', 'Segoe UI', sans-serif; }
.stApp { background: var(--ink); color: var(--white); }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1360px; padding: 1.2rem 2.4rem 3.5rem; }
h1,h2,h3,h4 { font-family: 'Manrope','DM Sans',sans-serif !important; color: var(--white) !important; letter-spacing: -.045em !important; font-weight: 800 !important; }
h1 { font-size: clamp(2rem, 3.5vw, 3.1rem) !important; line-height: 1.08 !important; }
h2 { font-size: 1.8rem !important; }
h3 { font-size: 1.2rem !important; }
p, label, .stMarkdown, .stCaption { color: var(--muted); }
[data-testid="stCaptionContainer"] p { color: #96958f !important; font-size: .82rem; }
.nav-brand { font-family: 'Manrope',sans-serif; font-size: 1.55rem; font-weight: 800; letter-spacing: -.07em; color: var(--white); padding: .45rem 0; }
.nav-brand span { color: var(--gold); }
.nav-rule { height: 1px; background: linear-gradient(90deg,var(--gold),rgba(232,184,46,.05)); margin: .55rem 0 2.2rem; }
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button { min-height: 44px; border-radius: 10px; border: 1px solid var(--line); background: transparent; color: var(--white); font-family: 'DM Sans',sans-serif; font-weight: 700; letter-spacing: .01em; transition: all .18s ease; }
[data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover { border-color: var(--gold); background: rgba(232,184,46,.10); color: var(--gold-soft); }
[data-testid="stButton"] button[kind="primary"] { background: var(--gold); border: 1px solid var(--gold); color: var(--ink); font-weight: 800; }
[data-testid="stButton"] button[kind="primary"]:hover { background: var(--gold-soft); border-color: var(--gold-soft); color: var(--ink); }
[data-testid="stFileUploader"] { background: #17191d; border: 1px dashed rgba(232,184,46,.65); border-radius: 13px; padding: 13px; }
[data-testid="stFileUploader"] label, [data-testid="stFileUploader"] small { color: var(--white) !important; }
[data-testid="stFileUploaderDropzone"] { background: #1d2025; border: 0; }
[data-testid="stTextArea"] textarea, [data-testid="stSelectbox"] > div > div { background: #17191d; color: var(--white); border: 1px solid #3b3d42; border-radius: 10px; }
[data-testid="stTextArea"] textarea:focus { border-color: var(--gold); box-shadow: 0 0 0 1px var(--gold); }
[data-testid="stProgress"] > div > div { background: var(--gold); }
.eyebrow { color: var(--gold); font-size: .72rem; font-weight: 800; letter-spacing: .17em; text-transform: uppercase; margin: 0 0 1rem; }
.hero-title { font-family: 'Manrope',sans-serif; color: var(--white); font-size: clamp(3.5rem,7vw,6.2rem); font-weight: 800; letter-spacing: -.085em; line-height: .94; margin: .5rem 0 1.5rem; }
.hero-title span { color: var(--gold); }
.hero-copy { color: #c0beb6; font-size: 1.04rem; line-height: 1.8; max-width: 510px; }
.dark-panel { background: linear-gradient(145deg,#24262b,#1b1d21); color: var(--white); border: 1px solid rgba(232,184,46,.28); border-radius: var(--radius); padding: 1.6rem; box-shadow: 0 18px 50px rgba(0,0,0,.20); }
.dark-panel h2,.dark-panel h3,.dark-panel label { color: var(--white) !important; }
.dark-panel p,.dark-panel .stMarkdown { color: var(--muted); }
.feature-card { background: #1a1c20; color: var(--white); border: 1px solid #303238; border-radius: 14px; padding: 1.25rem; min-height: 145px; transition: border-color .2s, transform .2s; }
.feature-card:hover { border-color: rgba(232,184,46,.65); transform: translateY(-2px); }
.feature-title { font-family: 'Manrope',sans-serif; font-weight: 800; font-size: 1rem; color: var(--gold); margin-bottom: .65rem; letter-spacing: -.02em; }
.feature-copy,.subtle-note { color: #aaa9a2; font-size: .86rem; line-height: 1.7; }
.metric-card { background: linear-gradient(145deg,#25272c,#1b1d21); color: var(--white); border: 1px solid #393b40; border-top: 2px solid var(--gold); border-radius: 14px; padding: 1.25rem 1.35rem; min-height: 135px; }
.metric-label { color: #b8b6ae; font-size: .7rem; font-weight: 800; text-transform: uppercase; letter-spacing: .12em; }
.metric-value { color: var(--white); font-family: 'Manrope',sans-serif; font-size: 2.3rem; font-weight: 800; margin: .55rem 0 .7rem; letter-spacing: -.06em; }
.metric-track,.score-track { height: 6px; background: #414249; border-radius: 99px; overflow: hidden; }
.metric-fill,.score-fill { height: 100%; background: linear-gradient(90deg,#c99618,var(--gold-soft)); border-radius: 99px; }
.skill-panel { background: #1c1e22; border: 1px solid #34363b; border-radius: 14px; padding: 1.3rem; min-height: 150px; color: var(--white); }
.skill-heading { font-family: 'Manrope',sans-serif; font-size: .94rem; font-weight: 800; color: var(--white); margin-bottom: 1rem; }
.skill-tag { display: inline-block; padding: 7px 11px; margin: 0 6px 8px 0; font-size: .76rem; font-weight: 700; border-radius: 7px; }
.skill-good { color: #f4d879; background: rgba(232,184,46,.12); border: 1px solid rgba(232,184,46,.34); }
.skill-missing { color: #c5c3bc; background: #27292e; border: 1px solid #41434a; }
.candidate-row { display: grid; grid-template-columns: 2fr 1fr 1fr 1.4fr; gap: 14px; align-items: center; padding: 16px 0; border-bottom: 1px solid #373940; font-size: 13px; color: var(--white); }
.candidate-name { font-weight: 700; overflow-wrap: anywhere; }
.table-head { font-size: 11px; font-weight: 800; text-transform: uppercase; color: var(--gold-soft); }
.stAlert { border-radius: 10px; }
.stExpander { border: 1px solid #383a40; border-radius: 12px; background: #1b1d21; }
[data-testid="stDataFrame"] { border: 1px solid #36383e; border-radius: 12px; overflow: hidden; }
[data-testid="stDataFrame"] * { font-family: 'DM Sans',sans-serif; }
hr { border-color: #34363b !important; }
@media(max-width:800px) { .block-container { padding-left: 1rem; padding-right: 1rem; } .hero-title { letter-spacing: -.06em; } .candidate-row { grid-template-columns: 1.5fr .8fr .8fr; } .candidate-row>:nth-child(3) { display:none; } }
</style>
""", unsafe_allow_html=True)


def go(page):
    st.session_state.page = page
    st.rerun()


def safe(value):
    import html
    return html.escape(str(value))


def metric_card(label, value, percent=0):
    width = max(0, min(100, float(percent)))
    return (f'<div class="metric-card"><div class="metric-label">{safe(label)}</div>'
            f'<div class="metric-value">{safe(value)}</div><div class="metric-track">'
            f'<div class="metric-fill" style="width:{width}%"></div></div></div>')


def skill_tags(skills, good=True):
    if not skills:
        return '<span class="subtle-note">None found</span>'
    css_class = "skill-good" if good else "skill-missing"
    return "".join(f'<span class="skill-tag {css_class}">{safe(skill)}</span>' for skill in skills)


# Top navigation
nav1, nav2, nav3, nav4, nav5 = st.columns([2.2, .8, .8, .9, 1.5])
with nav1:
    st.markdown('<div class="nav-brand">Resume<span>IQ</span></div>', unsafe_allow_html=True)
with nav2:
    if st.button("Home", use_container_width=True): go("home")
with nav3:
    if st.button("About", use_container_width=True): go("about")
with nav4:
    if st.button("Analysis", use_container_width=True, disabled=not st.session_state.results): go("analysis")
with nav5:
    if st.button("Candidates", use_container_width=True, disabled=not st.session_state.results): go("candidates")
st.markdown('<div class="nav-rule"></div>', unsafe_allow_html=True)

# HOME / UPLOAD
if st.session_state.page in ("home", "upload"):
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.markdown('<div class="eyebrow">RESUME SCREENING</div>', unsafe_allow_html=True)
        st.markdown('<div class="hero-title">Hire<br><span>Smarter.</span></div>', unsafe_allow_html=True)
        st.markdown('<div class="hero-copy">Upload resumes, paste a job description, and see match scores with matched and missing skills. Compare candidates and explore their extracted profiles.</div>', unsafe_allow_html=True)
        if st.button("Start Screening", use_container_width=False):
            st.session_state.page = "upload"
            st.rerun()
        st.write("")
        st.markdown('<div class="eyebrow">BUILT FOR CLEARER SCREENING</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
        st.markdown("### Upload resumes")
        uploaded_files = st.file_uploader("Drop PDF resumes here", type=["pdf"], accept_multiple_files=True, key="resume_uploads")
        st.markdown("### Job description")
        job_description = st.text_area("Paste the job description", value=st.session_state.job_description, height=170, key="job_description_input")
        st.caption("Upload one or more PDF resumes. ResumeIQ uses skill coverage, text similarity and (with your consent) Gemini AI analysis.")
        ai_consent = st.checkbox(
            "I have permission to submit these resumes and the job description to Google's Gemini API for AI analysis.",
            value=False,
            key="ai_resume_consent"
        )
        analyze_clicked = st.button("Analyze Resumes", type="primary", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        st.markdown('<div class="feature-card"><div class="feature-title">01 &nbsp; EXTRACT</div><div class="feature-copy" style="color:#e6c34b">Read PDF text and extract contact details, education, experience and projects.</div></div>', unsafe_allow_html=True)
    with f2:
        st.markdown('<div class="feature-card"><div class="feature-title">02 &nbsp; MATCH</div><div class="feature-copy" style="color:#e6c34b">Use TF-IDF, cosine similarity and skill coverage to calculate screening scores.</div></div>', unsafe_allow_html=True)
    with f3:
        st.markdown("<div class='feature-card'><div class='feature-title'>03 &nbsp; COMPARE</div><div class='feature-copy' style='color:#e6c34b'>Rank candidates and inspect each resume's matched and missing skills.</div></div>", unsafe_allow_html=True)

    if analyze_clicked:
        if not uploaded_files:
            st.error("Please upload at least one PDF resume.")
        elif not job_description.strip():
            st.error("Please enter a job description.")
        else:
            try:
                with st.spinner("Analyzing resumes and ranking candidates..."):
                    results, errors = analyze_multiple_resumes(
                        uploaded_files,
                        job_description,
                        use_gemini=ai_consent
                    )
                st.session_state.results = results
                st.session_state.errors = errors
                st.session_state.job_description = job_description
                st.session_state.selected_candidate = 0
                if results:
                    st.session_state.page = "analysis"
                    st.rerun()
                else:
                    st.error("No resumes could be analyzed. Check the uploaded PDFs.")
            except Exception as error:
                st.error(f"Analysis failed: {error}")

# ABOUT
elif st.session_state.page == "about":
    st.markdown('<div class="eyebrow">ABOUT THE PROJECT</div>', unsafe_allow_html=True)
    st.markdown("# Built by a student. Explains every score.")
    st.write("Resumes become text, text becomes numbers, and numbers become a clear match report.")
    a1, a2 = st.columns([1.2, 1])
    with a1:
        for number, title, description in [
            ("1", "Extract", "PyMuPDF reads PDF text, then contact details, skills, education, experience and projects are extracted."),
            ("2", "Match", "TF-IDF and cosine similarity compare resume text with the supplied job description."),
            ("3", "Explain", "Matched and missing skills make keyword coverage easier to inspect.")]:
            st.markdown(f'<div class="feature-card" style="margin:12px 0"><div class="feature-title">{number} &nbsp; {title}</div><div class="feature-copy" style="color:#e6c34b">{description}</div></div>', unsafe_allow_html=True)
    with a2:
        st.markdown('<div class="dark-panel"><h2 style="color:#f6bd00">TECH STACK</h2><p style="color:#e6c34b;font-size:22px;font-weight:800">Python<br>Scikit-learn<br>PyMuPDF<br>Streamlit</p></div>', unsafe_allow_html=True)
    st.caption("Scores indicate text similarity and keyword coverage, not hiring probability. Use the system to support human review, not as an automatic hiring decision.")

# RESUME ANALYSIS
elif st.session_state.page == "analysis":
    results = st.session_state.results
    if not results:
        st.info("No analysis is available yet.")
        if st.button("Back to upload"): go("upload")
    else:
        st.markdown('<div class="eyebrow">ANALYSIS / CANDIDATE REPORT</div>', unsafe_allow_html=True)
        options = list(range(len(results)))
        selected = st.selectbox("Choose a resume", options, index=min(st.session_state.selected_candidate, len(results)-1), format_func=lambda i: results[i]["resume_file"])
        st.session_state.selected_candidate = selected
        candidate = results[selected]
        req, pref = candidate["required_skills"], candidate["preferred_skills"]
        st.markdown(f"# Match report — {safe(candidate['resume_file'])}")
        st.caption(f"Rank #{candidate['rank']} · {candidate['candidate_status']} · Compared with the job description you supplied")
        m1, m2, m3 = st.columns(3, gap="medium")
        with m1: st.markdown(metric_card("Text similarity", f"{candidate['text_similarity_percentage']:.0f}%", candidate['text_similarity_percentage']), unsafe_allow_html=True)
        with m2: st.markdown(metric_card("Required skills", f"{req['match_percentage']:.0f}%", req['match_percentage']), unsafe_allow_html=True)
        with m3: st.markdown(metric_card("Preferred skills", f"{pref['match_percentage']:.0f}%", pref['match_percentage']), unsafe_allow_html=True)
        st.write("")
        s1, s2 = st.columns(2, gap="medium")
        with s1: st.markdown(f'<div class="skill-panel"><div class="skill-heading">Matched skills ({len(req["matched_skills"])})</div>{skill_tags(req["matched_skills"], True)}</div>', unsafe_allow_html=True)
        with s2: st.markdown(f'<div class="skill-panel"><div class="skill-heading">Missing skills ({len(req["missing_skills"])})</div>{skill_tags(req["missing_skills"], False)}</div>', unsafe_allow_html=True)
        st.write("")
        p1, p2 = st.columns(2, gap="medium")
        with p1: st.markdown(f'<div class="skill-panel"><div class="skill-heading">Preferred skills matched</div>{skill_tags(pref["matched_skills"], True)}</div>', unsafe_allow_html=True)
        with p2: st.markdown(f'<div class="skill-panel"><div class="skill-heading">Preferred skills missing</div>{skill_tags(pref["missing_skills"], False)}</div>', unsafe_allow_html=True)
        st.write("")
        ai = candidate.get("ai_analysis")
        if ai and ai.get("status") == "success":
            st.markdown("### Gemini AI assessment")
            st.caption(
                f"Semantic match: {ai['semantic_match_score']}% · "
                f"Model: {ai.get('model', GEMINI_MODEL)}"
            )
            st.write(ai.get("summary", ""))
            ai1, ai2 = st.columns(2, gap="medium")
            with ai1:
                st.markdown("**Candidate strengths**")
                for item in ai.get("strengths", []):
                    st.write(f"• {item}")
                st.markdown("**Relevant resume evidence**")
                for item in ai.get("relevant_evidence", []):
                    st.write(f"• {item}")
            with ai2:
                st.markdown("**Potential skill gaps**")
                for item in ai.get("skill_gaps", []):
                    st.write(f"• {item}")
                st.markdown("**Recommendations**")
                for item in ai.get("recommendations", []):
                    st.write(f"• {item}")
        elif ai and ai.get("status") == "unavailable":
            st.warning(
                "Gemini AI analysis was unavailable for this resume. "
                + ai.get("error", "Unknown API error")
            )
        else:
            st.info("Gemini AI analysis was not enabled for this screening. "
                    "TF-IDF and skill-based screening were used.")

        st.write("")
        with st.expander("View candidate profile details", expanded=False):
            info = candidate["candidate_information"]
            profile = candidate["profile_analysis"]
            c1, c2, c3 = st.columns(3)
            c1.write(f"**Email:** {info['email']}")
            c2.write(f"**Phone:** {info['phone']}")
            c3.write(f"**Experience:** {profile['experience_years']} years" if profile['experience_years'] is not None else "**Experience:** Not found")
            st.markdown("**Education**")
            st.write(", ".join(profile["education"]) if profile["education"] else "No recognized qualification found.")
            st.markdown("**Projects**")
            if profile["projects"]:
                for project in profile["projects"]: st.write(f"• {project}")
            else: st.write("No projects section detected in this resume.")
        st.caption("The overall score combines skill coverage with a similarity component. When Gemini is enabled, that component blends TF-IDF (35%) and Gemini semantic relevance (65%). Scores are decision-support signals, not hiring probabilities; review candidates fairly and manually.")
        if st.button("View all candidates", type="primary"): go("candidates")

# ALL CANDIDATES
elif st.session_state.page == "candidates":
    results = st.session_state.results
    if not results:
        st.info("No candidates available yet.")
        if st.button("Upload resumes"): go("upload")
    else:
        total = len(results)
        average_similarity = sum(x["text_similarity_percentage"] for x in results) / total
        top_score = max(x["overall_score"] for x in results)
        strong = sum(x["candidate_status"] == "Strong Match" for x in results)
        st.markdown('<div class="eyebrow">CANDIDATE OVERVIEW · RANKED BY MATCH SCORE</div>', unsafe_allow_html=True)
        st.markdown("# All candidates")
        st.write(f"{total} resumes screened. Average text similarity {average_similarity:.0f}%.")
        k1, k2, k3, k4 = st.columns(4, gap="small")
        with k1: st.markdown(metric_card("Resumes screened", str(total), min(total*20, 100)), unsafe_allow_html=True)
        with k2: st.markdown(metric_card("Average similarity", f"{average_similarity:.0f}%", average_similarity), unsafe_allow_html=True)
        with k3: st.markdown(metric_card("Top overall score", f"{top_score:.0f}%", top_score), unsafe_allow_html=True)
        with k4: st.markdown(metric_card("Strong matches", str(strong), strong/total*100), unsafe_allow_html=True)
        st.write("")
        st.markdown('<div class="dark-panel">', unsafe_allow_html=True)
        st.markdown("### Candidate ranking")
        for item in results:
            score = item["overall_score"]
            st.markdown(f'<div style="display:flex;justify-content:space-between;gap:12px;color:#f6bd00;font-weight:800;margin:18px 0 7px"><span>#{item["rank"]} &nbsp; {safe(item["resume_file"])}</span><span>{score:.0f}%</span></div><div class="score-track"><div class="score-fill" style="width:{score}%"></div></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        st.write("")
        st.markdown("### Candidate comparison")
        dataframe = create_candidate_dataframe(results)
        st.dataframe(dataframe, use_container_width=True, hide_index=True)
        chosen = st.selectbox("Select a candidate to inspect", list(range(total)), format_func=lambda i: results[i]["resume_file"], key="candidate_detail_select")
        if st.button("Open candidate analysis", type="primary"):
            st.session_state.selected_candidate = chosen
            go("analysis")
        st.download_button("Download candidate ranking CSV", data=dataframe.to_csv(index=False).encode("utf-8"), file_name="candidate_ranking_report.csv", mime="text/csv")
        report = json.dumps(results, indent=4)
        st.download_button("Download full JSON report", data=report, file_name="candidate_screening_report.json", mime="application/json")
        if st.session_state.errors:
            with st.expander(f"Files that could not be analyzed ({len(st.session_state.errors)})"):
                for error in st.session_state.errors:
                    st.error(f"{error['resume_file']}: {error['error']}")
        st.caption("Scores are screening aids, not hiring probabilities. Gemini analysis is generated from resume text and may be inaccurate. Final decisions require human review.")

st.markdown('<div class="nav-rule" style="margin-top:42px"></div>', unsafe_allow_html=True)
st.markdown('<div class="subtle-note" style="text-align:center">ResumeIQ · Intelligent Resume Screening · Python · Streamlit · Scikit-learn · PyMuPDF</div>', unsafe_allow_html=True)
