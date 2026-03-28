import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="🎬 Sentiment Analyzer", page_icon="🎬", layout="wide")

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&display=swap');
html, body, [class*="css"], [class*="st-"] { font-family: 'Sora', sans-serif !important; }

@media (prefers-color-scheme: light) {
    :root { --bg:#F2E3BB; --card:#ffffff; --border:#C0B87A; --accent:#005F02; --accent2:#427A43; --text:#1a1a0a; --subtext:#427A43; }
}
@media (prefers-color-scheme: dark) {
    :root { --bg:#071407; --card:#0d2a0d; --border:#427A43; --accent:#C0B87A; --accent2:#F2E3BB; --text:#F2E3BB; --subtext:#C0B87A; }
}

.stApp { background-color: var(--bg) !important; }

.hero-title { font-size: 2.8rem; font-weight: 700; color: var(--accent); letter-spacing: -1px; margin-bottom: 0.2rem; }
.hero-sub   { font-size: 1rem; color: var(--subtext); margin-bottom: 2rem; }

.section-title {
    font-size: 1.2rem; font-weight: 600; color: var(--text);
    border-left: 5px solid var(--accent); padding-left: 0.75rem; margin: 1.8rem 0 1rem 0;
}

div[data-testid="stMetric"] {
    background-color: var(--card) !important; border: 1.5px solid var(--border) !important;
    border-radius: 14px !important; padding: 1rem 1.2rem !important;
}
div[data-testid="stMetric"] label { color: var(--subtext) !important; font-size: 0.8rem !important; }
div[data-testid="stMetric"] div[data-testid="stMetricValue"] { color: var(--accent) !important; font-weight: 700 !important; }

button[data-baseweb="tab"] { color: var(--subtext) !important; font-family: 'Sora', sans-serif !important; font-weight: 600 !important; }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--accent) !important; border-bottom: 3px solid var(--accent) !important; }

div[data-testid="stButton"] button {
    background-color: var(--accent) !important; color: var(--bg) !important;
    border: none !important; border-radius: 10px !important;
    font-family: 'Sora', sans-serif !important; font-weight: 600 !important;
    font-size: 1rem !important; padding: 0.6rem 1.5rem !important; transition: opacity 0.2s ease;
}
div[data-testid="stButton"] button:hover { opacity: 0.85 !important; }

.result-positive {
    background: linear-gradient(135deg, #005F02, #427A43);
    border: 2px solid #C0B87A; border-radius: 16px;
    padding: 2rem; text-align: center; margin-top: 1rem;
}
.result-negative {
    background: linear-gradient(135deg, #5F0000, #7A4242);
    border: 2px solid #C0B87A; border-radius: 16px;
    padding: 2rem; text-align: center; margin-top: 1rem;
}
.result-emoji { font-size: 3rem; margin-bottom: 0.3rem; }
.result-label { color: #F2E3BB; font-size: 2rem; font-weight: 700; margin: 0; }
.result-conf  { color: #C0B87A; font-size: 1rem; margin-top: 0.4rem; }
</style>
""", unsafe_allow_html=True)


# ─── Load & Train ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_and_train():
    nltk.download('stopwords', quiet=True)
    stop_words = stopwords.words('english')

    df = pd.read_csv('IMDB Dataset.csv')
    df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})

    def clean(text):
        text = re.sub(r'<.*?>',       '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text.lower().strip()

    df['clean'] = df['review'].apply(clean)

    X_train, X_test, y_train, y_test = train_test_split(
        df['clean'], df['label'], test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=10000, stop_words=stop_words, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    model = MultinomialNB(alpha=0.1)
    model.fit(X_train_vec, y_train)

    y_pred  = model.predict(X_test_vec)
    acc     = accuracy_score(y_test, y_pred)
    cm      = confusion_matrix(y_test, y_pred)
    report  = classification_report(y_test, y_pred, target_names=['Negative', 'Positive'], output_dict=True)

    return model, vectorizer, clean, acc, cm, report, df

model, vectorizer, clean_fn, acc, cm, report, df = load_and_train()


# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🎬 Sentiment Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Naive Bayes · TF-IDF · IMDB 50K Reviews · Positive / Negative Classification</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📊 Model Performance", "📈 Confusion Matrix", "🔍 Analyze Review"])


# ══════════════════════════════════════════════════════════════
# TAB 1 — Model Performance
# ══════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">Overall Performance</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy",         f"{acc*100:.2f}%")
    col2.metric("Total Reviews",    f"{len(df):,}")
    col3.metric("Training Size",    "40,000")
    col4.metric("Test Size",        "10,000")

    st.markdown('<div class="section-title">Per-Class Metrics</div>', unsafe_allow_html=True)
    metrics_df = pd.DataFrame({
        'Class':     ['Negative', 'Positive'],
        'Precision': [f"{report['Negative']['precision']:.4f}", f"{report['Positive']['precision']:.4f}"],
        'Recall':    [f"{report['Negative']['recall']:.4f}",    f"{report['Positive']['recall']:.4f}"],
        'F1-Score':  [f"{report['Negative']['f1-score']:.4f}",  f"{report['Positive']['f1-score']:.4f}"],
    })
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-title">Dataset Distribution</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(6, 3))
    fig.patch.set_facecolor('#FDF6E3')
    ax.set_facecolor('#FDF6E3')
    counts = df['sentiment'].value_counts()
    ax.bar(['Negative', 'Positive'], counts.values, color=['#7A4242', '#427A43'], edgecolor='#C0B87A', linewidth=0.8)
    ax.set_ylabel('Count', color='#427A43')
    ax.set_title('Dataset Balance', color='#005F02', fontweight='bold')
    ax.tick_params(colors='#427A43')
    for spine in ax.spines.values(): spine.set_edgecolor('#C0B87A')
    st.pyplot(fig)


# ══════════════════════════════════════════════════════════════
# TAB 2 — Confusion Matrix
# ══════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">Confusion Matrix</div>', unsafe_allow_html=True)

    fig2, ax2 = plt.subplots(figsize=(6, 5))
    fig2.patch.set_facecolor('#FDF6E3')
    ax2.set_facecolor('#FDF6E3')
    im = ax2.imshow(cm, cmap='Greens')
    ax2.set_xticks([0,1]); ax2.set_yticks([0,1])
    ax2.set_xticklabels(['Negative', 'Positive'], color='#427A43')
    ax2.set_yticklabels(['Negative', 'Positive'], color='#427A43')
    ax2.set_xlabel('Predicted', color='#427A43')
    ax2.set_ylabel('Actual',    color='#427A43')
    ax2.set_title('Confusion Matrix — Test Set (10K)', color='#005F02', fontweight='bold')
    for i in range(2):
        for j in range(2):
            ax2.text(j, i, f'{cm[i,j]:,}', ha='center', va='center', fontsize=14, fontweight='bold', color='#005F02')
    plt.colorbar(im)
    plt.tight_layout()
    st.pyplot(fig2)


# ══════════════════════════════════════════════════════════════
# TAB 3 — Analyze Review
# ══════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-title">Enter a Movie Review</div>', unsafe_allow_html=True)
    st.caption("Type any movie review — the model will predict Positive or Negative with confidence score.")

    review_input = st.text_area("Your Review", placeholder="e.g. This movie was absolutely amazing! The acting was superb...", height=150)

    if st.button("🔍 Analyze Sentiment", use_container_width=True):
        if review_input.strip() == "":
            st.warning("Please enter a review first!")
        else:
            cleaned    = clean_fn(review_input)
            vectorized = vectorizer.transform([cleaned])
            prediction = model.predict(vectorized)[0]
            proba      = model.predict_proba(vectorized)[0]
            confidence = proba[prediction] * 100

            if prediction == 1:
                st.markdown(f"""
                <div class="result-positive">
                    <div class="result-emoji">😊</div>
                    <div class="result-label">Positive</div>
                    <div class="result-conf">Confidence: {confidence:.1f}%</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-negative">
                    <div class="result-emoji">😞</div>
                    <div class="result-label">Negative</div>
                    <div class="result-conf">Confidence: {confidence:.1f}%</div>
                </div>""", unsafe_allow_html=True)
