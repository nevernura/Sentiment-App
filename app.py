"""
Streamlit Sentiment Demo — zero-credit, fast-loading.

Stage 1: stream a 100-row sample CSV from GitHub Raw + optional live BeautifulSoup scrape (3 reviews).
Stage 2: pure-Python regex preprocessing (no NLTK / SpaCy).
Stage 3: local TF-IDF + LogReg pipeline loaded from sentiment_pipeline.pkl via joblib.
"""
from __future__ import annotations

import re
from io import StringIO

import joblib
import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup

# -----------------------------------------------------------------------------
# Config — point these at YOUR GitHub raw URLs after you push the repo.
# -----------------------------------------------------------------------------
GITHUB_RAW_SAMPLE_CSV = (
    "https://raw.githubusercontent.com/<user>/<repo>/main/sample_reviews.csv"
)
LOCAL_SAMPLE_FALLBACK = "sample_reviews.csv"
MODEL_PATH = "sentiment_pipeline.pkl"

st.set_page_config(page_title="Lightweight Sentiment Demo", page_icon="💬", layout="wide")

# -----------------------------------------------------------------------------
# Cached loaders
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner="Streaming sample from GitHub…", ttl=3600)
def load_sample() -> pd.DataFrame:
    try:
        r = requests.get(GITHUB_RAW_SAMPLE_CSV, timeout=5)
        r.raise_for_status()
        return pd.read_csv(StringIO(r.text))
    except Exception:
        return pd.read_csv(LOCAL_SAMPLE_FALLBACK)


# -----------------------------------------------------------------------------
# Stage 2 — pure-Python preprocessing (no heavy NLP libs)
# -----------------------------------------------------------------------------
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "of", "to", "in", "on",
    "for", "with", "is", "are", "was", "were", "be", "been", "being", "it",
    "this", "that", "these", "those", "i", "you", "he", "she", "we", "they",
    "my", "your", "our", "their", "at", "by", "as", "from",
}
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTISPACE_RE = re.compile(r"\s+")


def preprocess(text: str) -> dict:
    """Show each transformation step in the UI."""
    steps = {"original": text}
    t = _URL_RE.sub(" ", text)
    steps["urls_removed"] = t
    t = _HTML_RE.sub(" ", t).lower()
    steps["html_stripped_lowercased"] = t
    t = _NON_ALPHA_RE.sub(" ", t)
    steps["punct_removed"] = t
    tokens = [w for w in _MULTISPACE_RE.sub(" ", t).strip().split() if w not in _STOPWORDS and len(w) > 1]
    steps["tokenized_no_stopwords"] = tokens
    return steps


# -----------------------------------------------------------------------------
# Stage 1 — live scrape (3 reviews max, hardcoded-style demo)
# -----------------------------------------------------------------------------
def scrape_reviews(url: str, limit: int = 3) -> list[str]:
    r = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    candidates = soup.find_all(["p", "blockquote", "li"])
    out: list[str] = []
    for el in candidates:
        txt = el.get_text(strip=True)
        if 40 <= len(txt) <= 400:
            out.append(txt)
        if len(out) >= limit:
            break
    return out


# -----------------------------------------------------------------------------
# UI
# -----------------------------------------------------------------------------
st.title("💬 Lightweight Sentiment Analysis")
st.caption("TF-IDF + Logistic Regression · pure-Python preprocessing · sample streamed from GitHub")

model = load_model()
sample = load_sample()

tab1, tab2, tab3 = st.tabs(["🔮 Predict", "🧹 Preprocessing", "📊 Sample dataset"])

with tab1:
    st.subheader("Try a review")
    text = st.text_area("Review text", "I absolutely love this, works perfectly!", height=120)
    if st.button("Analyze", type="primary"):
        proba = model.predict_proba([text])[0]
        label = "Positive 😊" if proba[1] >= 0.5 else "Negative 😞"
        st.metric("Prediction", label, f"{max(proba) * 100:.1f}% confidence")
        st.progress(float(proba[1]), text=f"Positive probability: {proba[1]:.2f}")

    st.divider()
    st.subheader("Or scrape 3 reviews from a URL")
    url = st.text_input("Page URL", "https://news.ycombinator.com/")
    if st.button("Scrape & analyze"):
        try:
            reviews = scrape_reviews(url)
            if not reviews:
                st.warning("No suitable text blocks found.")
            for rv in reviews:
                p = model.predict_proba([rv])[0]
                with st.container(border=True):
                    st.write(rv)
                    st.caption(f"neg={p[0]:.2f} · pos={p[1]:.2f}")
        except Exception as e:
            st.error(f"Scrape failed: {e}")

with tab2:
    st.subheader("Pure-Python preprocessing pipeline")
    demo = st.text_input("Input", "Check out https://example.com — it's <b>AMAZING</b>!!!")
    steps = preprocess(demo)
    for name, value in steps.items():
        st.markdown(f"**{name}**")
        st.code(value if isinstance(value, str) else " · ".join(value))

with tab3:
    st.subheader(f"Sample reviews ({len(sample)} rows, streamed from GitHub Raw)")
    st.dataframe(sample, use_container_width=True)
    st.caption("Full baseline_reviews.csv stays on Kaggle. Only this tiny slice ships to the app.")
