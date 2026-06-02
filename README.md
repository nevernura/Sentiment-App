# Lightweight Sentiment Demo

Zero-credit, fast-loading Streamlit app following the three-stage optimized architecture.

## Files
- `app.py` — Streamlit app (Stages 1–3 deployment layer)
- `train_model.py` — Run once (Kaggle/local) to produce `sentiment_pipeline.pkl`
- `sentiment_pipeline.pkl` — TF-IDF + Logistic Regression pipeline (~4 KB)
- `sample_reviews.csv` — Tiny sample for streaming from GitHub Raw
- `requirements.txt` — Minimal deps, no NLTK/SpaCy/Transformers

## Quick start
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
1. Push this folder to a GitHub repo.
2. In `app.py`, set `GITHUB_RAW_SAMPLE_CSV` to your repo's raw URL for `sample_reviews.csv`.
3. Deploy on [Streamlit Community Cloud](https://share.streamlit.io) — point it at `app.py`.

## Architecture
| Stage | Heavy approach | Used here |
|---|---|---|
| 1 Data | Live scrape thousands of rows | 100-row sample streamed from GitHub Raw + optional 3-review live scrape |
| 2 NLP | NLTK / SpaCy | Pure Python + `re` |
| 3 Model | HF Inference API / DistilBERT | Local `joblib.load` of TF-IDF + LogReg `.pkl` |

## Retraining
Replace the seed corpus in `train_model.py` with your scraped `baseline_reviews.csv`, then:
```bash
python train_model.py
```
Commit the new `sentiment_pipeline.pkl` and `sample_reviews.csv` to GitHub.
