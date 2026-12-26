# Email Spam Detection

Classifies emails as spam or ham (not spam) using TF-IDF and machine learning, with a Streamlit web app.

## Results

Dataset: Enron spam data, 30,493 emails after removing empty and duplicate ones.

| Model | Cross-validation F1 |
| --- | --- |
| Naive Bayes | 0.984 |
| Logistic Regression | 0.984 |

Selected model: Logistic Regression, test F1 = 0.989.

## How to run

1. Install the libraries: `pip install -r requirements.txt`
2. Download `enron_spam_data.zip` from https://github.com/MWiechmann/enron_spam_data and extract the CSV into this folder.
3. Train the model: `python spam_detection.py enron_spam_data.csv`
4. Start the app: `python -m streamlit run app.py`

On Windows, use `py` if `python` is not found.

## Files

- `spam_detection.py`: cleaning, training and evaluation
- `app.py`: web app
- `requirements.txt`: required libraries

## Limitations

The emails are old and mostly from one company, so newer or personal emails may be classified less accurately.
