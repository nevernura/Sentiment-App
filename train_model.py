"""
Stage 3 (Kaggle side): Train a tiny TF-IDF + Logistic Regression sentiment pipeline.
Run once on Kaggle/local; commit the resulting .pkl + sample_reviews.csv to GitHub.
"""
import pandas as pd, joblib, random, re
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# --- Seed corpus (replace with your scraped baseline_reviews.csv on Kaggle) ---
POS = [
    "Excellent product, works perfectly and exceeded my expectations",
    "Absolutely love it, fast delivery and great quality",
    "Five stars, highly recommend to everyone",
    "Amazing value for the price, very satisfied",
    "Top notch service, will buy again",
    "Fantastic experience from start to finish",
    "Great build quality, feels premium",
    "Easy to use and works as advertised",
    "Wonderful customer support, super helpful",
    "Best purchase I have made this year",
    "Solid performance and beautiful design",
    "Exactly what I needed, perfect fit",
    "Impressed by how well it works",
    "Smooth setup, no issues at all",
    "Worth every penny, brilliant",
]
NEG = [
    "Terrible quality, broke after one day",
    "Do not buy, complete waste of money",
    "Awful customer service, never responded",
    "Disappointed, product does not match description",
    "Cheaply made and stopped working quickly",
    "Worst purchase ever, returning immediately",
    "Defective on arrival, very frustrating",
    "Slow shipping and damaged packaging",
    "Misleading advertising, terrible experience",
    "Useless product, save your money",
    "Poor build quality, fell apart",
    "Hated it, asked for a refund",
    "Bad design, uncomfortable to use",
    "Totally unreliable, crashes constantly",
    "Overpriced garbage, deeply regret buying",
]

df = pd.DataFrame(
    {"review": POS + NEG, "label": [1] * len(POS) + [0] * len(NEG)}
)

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=5000, lowercase=True, strip_accents="unicode")),
    ("clf", LogisticRegression(max_iter=1000, C=4.0)),
])
pipe.fit(df["review"], df["label"])

print("Train accuracy:", pipe.score(df["review"], df["label"]))
for t in ["I love this so much", "complete waste of time", "okay but nothing special"]:
    p = pipe.predict_proba([t])[0]
    print(f"  {t!r} -> neg={p[0]:.2f} pos={p[1]:.2f}")

joblib.dump(pipe, "/mnt/documents/sentiment-app/sentiment_pipeline.pkl", compress=3)

# Tiny sample CSV for Streamlit to stream from GitHub Raw
random.seed(0)
sample = df.sample(frac=1, random_state=0).reset_index(drop=True)
sample.to_csv("/mnt/documents/sentiment-app/sample_reviews.csv", index=False)
print("Wrote pkl and sample_reviews.csv")
