"""Email spam detection. Run: python spam_detection.py emails.csv"""
import re
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


def load_data(path):
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    cols = {c.lower(): c for c in df.columns}
    label = next(cols[c] for c in ("spam/ham", "label", "category", "v1") if c in cols)
    text = next(cols[c] for c in ("message", "text", "v2") if c in cols)
    body = df[text].fillna("").astype(str)
    if "subject" in cols:
        body = df[cols["subject"]].fillna("").astype(str) + " " + body
    labels = df[label].astype(str).str.strip().str.lower()
    out = pd.DataFrame({"text": body, "label": labels.map({"spam": 1, "1": 1, "ham": 0, "0": 0})})
    out = out.dropna().drop_duplicates(subset="text")
    out = out[out.text.str.strip() != ""]
    return out.astype({"label": int})


def clean(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " url ", text)
    text = re.sub(r"\d+", " number ", text)
    return re.sub(r"[^a-z\s]", " ", text)


def main(path):
    df = load_data(path)
    print("Emails:", len(df))
    print(df.label.value_counts().rename({0: "ham", 1: "spam"}))

    # Exploratory analysis
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    df.label.value_counts().sort_index().rename({0: "ham", 1: "spam"}).plot.bar(ax=a, title="Class balance")
    df.assign(words=df.text.str.split().str.len()).groupby("label").words.median().rename(
        {0: "ham", 1: "spam"}).plot.bar(ax=b, title="Median words per email")
    fig.tight_layout()
    fig.savefig("eda.png")

    X_train, X_test, y_train, y_test = train_test_split(
        df.text, df.label, test_size=0.2, stratify=df.label, random_state=42)

    models = {"Naive Bayes": MultinomialNB(),
              "Logistic Regression": LogisticRegression(max_iter=1000)}
    pipes, scores = {}, {}
    for name, model in models.items():
        pipes[name] = make_pipeline(
            TfidfVectorizer(preprocessor=clean, stop_words="english", max_features=20000), model)
        scores[name] = cross_val_score(pipes[name], X_train, y_train, cv=5, scoring="f1").mean()
        print(f"{name}: cross-validation F1 = {scores[name]:.3f}")

    best = max(scores, key=scores.get)
    pipe = pipes[best].fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print(f"\nBest model: {best}, test F1 = {f1_score(y_test, pred):.3f}")
    print(classification_report(y_test, pred, target_names=["ham", "spam"]))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["ham", "spam"])
    plt.savefig("confusion_matrix.png")
    joblib.dump(pipe, "spam_model.joblib")


if __name__ == "__main__":
    # Import from the module name so the saved model loads inside app.py
    import spam_detection
    spam_detection.main(sys.argv[1] if len(sys.argv) > 1 else "emails.csv")
