import re
import pickle
import streamlit as st
import nltk
from sklearn.metrics.pairwise import cosine_similarity

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# =========================
# NLTK Setup (run once)
# =========================
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# =========================
# Load Models
# =========================
svc_model = pickle.load(open("svc.pkl", "rb"))
tfidf_vectorizer = pickle.load(open("tfidf.pkl", "rb"))

# =========================
# Label Mapping
# =========================
LABEL_MAPPING = {
    0: 'Advocate',
    1: 'Arts',
    2: 'Automation Testing',
    3: 'Blockchain',
    4: 'Business Analyst',
    5: 'Civil Engineer',
    6: 'Data Science',
    7: 'Database',
    8: 'DevOps Engineer',
    9: 'DotNet Developer',
    10: 'ETL Developer',
    11: 'Electrical Engineering',
    12: 'HR',
    13: 'Hadoop',
    14: 'Health and Fitness',
    15: 'Java Developer',
    16: 'Mechanical Engineer',
    17: 'Network Security Engineer',
    18: 'Operations Manager',
    19: 'PMO',
    20: 'Python Developer',
    21: 'SAP Developer',
    22: 'Sales',
    23: 'Testing',
    24: 'Web Designing'
}

# =========================
# Text Preprocessing
# =========================
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def clean_resume(text: str) -> str:
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"@\S+|#\S+", " ", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = text.lower()

    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [lemmatizer.lemmatize(t, pos="v") for t in tokens]

    return " ".join(tokens)

# =========================
# Streamlit App
# =========================
def calculate_similarity(resume_text, jd_text):
    resume_vec = tfidf_vectorizer.transform([resume_text])
    jd_vec = tfidf_vectorizer.transform([jd_text])

    similarity_score = cosine_similarity(resume_vec, jd_vec)[0][0]
    return round(similarity_score * 100, 2)


def main():
    st.set_page_config(page_title="Resume Scanner", layout="centered")

    st.title("📄 Resume Scanner")
    st.caption("AI-powered resume category prediction using NLP")

    uploaded_file = st.file_uploader(
        "Upload your resume (TXT format recommended)",
        type=["txt", "pdf"]
    )

    if uploaded_file:
        with st.spinner("Analyzing resume..."):
            try:
                raw_text = uploaded_file.read().decode("utf-8")
            except UnicodeDecodeError:
                raw_text = uploaded_file.read().decode("latin-1")

            cleaned_text = clean_resume(raw_text)
            vectorized_text = tfidf_vectorizer.transform([cleaned_text])

            prediction_id = svc_model.predict(vectorized_text)[0]
            prediction_label = LABEL_MAPPING.get(prediction_id, "Unknown")

        st.success("Analysis Complete")
        st.markdown("### 🔍 Predicted Resume Category")
        st.metric(label="Category", value=prediction_label)
        st.caption(f"Encoded Class ID: {prediction_id}")

        with st.expander("See cleaned resume text"):
            st.write(cleaned_text)
            
    st.markdown("### 🧾 Job Description Matching")

    jd_text = st.text_area(
    "Paste the Job Description here",
    height=200,
    placeholder="Paste job requirements, skills, responsibilities...")

    if jd_text.strip():
        cleaned_jd = clean_resume(jd_text)
        match_score = calculate_similarity(cleaned_text, cleaned_jd)

        st.markdown("### 📊 Resume–JD Match Score")
        st.progress(match_score / 100)
        st.metric(label="Match Percentage", value=f"{match_score}%")

# =========================
# Run App
# =========================
if __name__ == "__main__":
    main()
