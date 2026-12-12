# Email Spam Detection System

A modular end-to-end machine learning application built with **Python**, **Scikit-learn**, **NLTK**, **Pandas**, **NumPy**, and **Streamlit** that classifies emails as **Spam** or **Not Spam (Ham)** using TF-IDF features and compares **Multinomial Naive Bayes** against a **Multi-Layer Perceptron (MLP)** neural network.

---

## Project Overview

Unwanted and malicious emails—ranging from promotional spam to credential-harvesting phishing—degrade user productivity and pose security risks. This project implements a complete, reproducible NLP classification pipeline: downloading and parsing the SpamAssassin public email corpus, cleaning raw RFC-2822 emails with NLTK, converting text into TF-IDF vectors without data leakage, training and evaluating two distinct classifiers on an identical 80:20 split, and serving real-time predictions through an interactive Streamlit dashboard.

---

## Problem Statement

Given raw email content (subject and body, which may contain HTML markup, URLs, punctuation, and irregular casing), accurately distinguish **Spam (`1`)** from legitimate **Ham (`0`)** emails while minimizing both:
- **False Positives (FP):** Legitimate emails flagged as Spam (causing users to miss important messages).
- **False Negatives (FN):** Spam emails routed to the inbox (exposing users to clutter or phishing).

---

## Objectives

1. Build a clean, reproducible Pandas + NLTK text preprocessing pipeline that handles missing values, deduplicates messages, and strips noise (HTML tags, URLs, punctuation, stopwords).
2. Prevent data leakage by splitting data `80:20` before fitting the `TfidfVectorizer` exclusively on the training set.
3. Implement and compare a classic probabilistic baseline (**Multinomial Naive Bayes**) and a neural network (**Multi-Layer Perceptron**) on the exact same train/test split.
4. Evaluate both models quantitatively using Accuracy, Precision, Recall, F1-score, Confusion Matrices, and Classification Reports.
5. Deploy a responsive **Streamlit** web application with live classification, confidence probabilities, sample email testing, and evaluation visualizations.

---

## Technologies Used

| Category | Tools / Libraries |
| :--- | :--- |
| **Language** | Python 3.13 |
| **Machine Learning** | Scikit-learn (`TfidfVectorizer`, `MultinomialNB`, `MLPClassifier`) |
| **NLP & Preprocessing** | NLTK (`word_tokenize`, `stopwords`) |
| **Data Processing** | Pandas, NumPy |
| **Model Persistence** | Joblib |
| **Visualization** | Matplotlib |
| **Web Frontend** | Streamlit |

---

## Dataset Description and Source

- **Source:** [Apache SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/)
  - `20030228_easy_ham.tar.bz2` (Ham = `0`)
  - `20030228_hard_ham.tar.bz2` (Ham = `0`)
  - `20030228_spam.tar.bz2` (Spam = `1`)
  - `20050311_spam_2.tar.bz2` (Spam = `1`)
- **Dataset Statistics (Observed Pipeline Run):**
  - Raw parsed emails: **4,646** (saved to `data/spamassassin_emails.csv`)
  - After missing-value filtering & raw deduplication: **4,540** (`106` duplicates removed)
  - After text cleaning & post-clean deduplication: **4,493** unique emails
  - **Training Set (80%):** **3,594** emails (`1,420` Spam, `2,174` Ham)
  - **Testing Set (20%):** **899** emails (`355` Spam, `544` Ham)

---

## System Architecture

```text
Raw SpamAssassin Corpus (.tar.bz2) / CSV
        │
        ▼
[src/preprocessing.py]
  ├─ Pandas loading, label normalization (Spam=1, Ham=0)
  ├─ Missing value & duplicate removal
  ├─ NLTK cleaning (lowercase, HTML/URL/punctuation removal, tokenize, stopwords)
  ├─ Stratified 80:20 Train / Test Split
  └─ TfidfVectorizer fit ONLY on Train -> transform Train & Test (5,000 features)
        │
        ├──────────────────────────────┐
        ▼                              ▼
[src/train.py]                  [src/evaluate.py]
  ├─ MultinomialNB                ├─ Accuracy, Precision, Recall, F1
  ├─ MLPClassifier (128, 64)      ├─ Separate Confusion Matrices
  └─ Joblib -> models/*.joblib    └─ Comparison CSV, JSON & PNG charts
        │
        ▼
[src/predict.py] ◄── [app.py (Streamlit Dashboard)]
  ├─ Cached artifact loading (@st.cache_resource)
  ├─ Identical clean_text() preprocessing
  └─ Live Spam / Not Spam predictions + probabilities
```

### Folder Structure

```text
email-spam-classifier/
  data/
    spamassassin_emails.csv
  models/
    tfidf_vectorizer.joblib
    naive_bayes_model.joblib
    mlp_model.joblib
    evaluation/
      confusion_matrix_naive_bayes.png
      confusion_matrix_mlp.png
      metrics_comparison.png
      model_comparison.csv
      evaluation_metrics.json
      evaluation_summary.txt
  src/
    preprocessing.py
    train.py
    predict.py
    evaluate.py
  app.py
  requirements.txt
  README.md
```

---

## Data Preprocessing Steps

Implemented in `src/preprocessing.py`:
1. **Missing Value & Label Validation:** Drops rows with missing text/labels or whitespace-only bodies, and standardizes labels strictly to `1` (Spam) and `0` (Ham).
2. **Deduplication:** Drops exact duplicate emails both before and after normalization so repeated spam campaigns do not skew train/test distributions.
3. **Lowercasing:** Converts all characters to lowercase.
4. **HTML Tag Removal:** Strips `<script>`/`<style>` blocks, HTML markup tags, and unescapes HTML entities.
5. **URL Removal:** Removes `http://`, `https://`, `ftp://`, and `www.` links.
6. **Punctuation & Special Character Removal:** Removes non-alphanumeric characters and collapses extra whitespace.
7. **Tokenization & Stopword Removal:** Tokenizes text with `nltk.word_tokenize` and removes English stopwords via `nltk.corpus.stopwords`.
8. **Leakage-Free Splitting:** Performs an 80:20 stratified `train_test_split` (`random_state=42`) before fitting `TfidfVectorizer` exclusively on the training set.

---

## TF-IDF Explanation

**TF-IDF (Term Frequency–Inverse Document Frequency)** converts cleaned email text into sparse numerical vectors:
- **Term Frequency (TF):** Measures how frequently a word or 2-gram appears in an email (using sublinear scaling `1 + log(tf)` via `sublinear_tf=True`).
- **Inverse Document Frequency (IDF):** Down-weights terms that appear across many emails in the training corpus and emphasizes discriminative terms (e.g., phishing/promotional phrases vs. routine work terminology).
- **Configuration:** `max_features=5000`, `ngram_range=(1, 2)` (unigrams + bigrams), `min_df=2`, `sublinear_tf=True`.

---

## Naive Bayes Algorithm Explanation

**Multinomial Naive Bayes (`MultinomialNB`)** is a probabilistic linear classifier well suited for discrete/TF-IDF text counts:
- Estimates class prior probabilities $P(\text{Spam})$ and $P(\text{Ham})$ and class-conditional feature likelihoods $P(w_i \mid y)$ with Laplace smoothing (`alpha=1.0`).
- Assumes conditional independence between TF-IDF features given the class label.
- Despite this simplifying assumption, it trains almost instantaneously (`0.0048s` on our dataset), resists overfitting on high-dimensional sparse vocabularies, and provides calibrated class probabilities.

---

## MLP Architecture and Explanation

**Multi-Layer Perceptron (`MLPClassifier`)** is a feed-forward neural network capable of learning non-linear combinations of TF-IDF features:
- **Architecture:**
  - **Input Layer:** `5,000` neurons (TF-IDF unigram/bigram features)
  - **Hidden Layer 1:** `128` neurons with **ReLU** activation
  - **Hidden Layer 2:** `64` neurons with **ReLU** activation
  - **Output Layer:** Binary classification head (`Spam` vs. `Ham`)
- **Optimization & Regularization:**
  - Optimizer: **Adam** (`solver="adam"`, `learning_rate_init=0.001`)
  - L2 penalty: `alpha=0.0001`
  - **Early Stopping:** Enabled (`early_stopping=True`, `validation_fraction=0.1`, `n_iter_no_change=5`, `max_iter=50`), stopping training at epoch `16/50` (`best_validation_score_=0.9972`, duration `8.2428s`).

---

## Model Evaluation Metrics

Evaluated on the **899** holdout test emails (`544` Ham, `355` Spam) via `src/evaluate.py`:

| Model | Accuracy | Precision | Recall | F1-Score | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multinomial Naive Bayes** | 0.9611 | 0.9734 | 0.9268 | 0.9495 | 535 | 9 | 26 | 329 |
| **Multi-Layer Perceptron (MLP)** | 0.9855 | 0.9942 | 0.9690 | 0.9815 | 542 | 2 | 11 | 344 |

- **False Positives (FP):** Legitimate emails flagged as Spam (`9 / 544 = 1.65%` for Naive Bayes; `2 / 544 = 0.37%` for MLP).
- **False Negatives (FN):** Spam emails missed and left in the inbox (`26 / 355 = 7.32%` for Naive Bayes; `11 / 355 = 3.10%` for MLP).
- **Comparison Summary:** On this dataset (`3,594` training emails), the MLP achieved `+0.0320` higher F1-score and `+0.0245` higher accuracy by capturing non-linear word/phrase interactions across its hidden layers, whereas Naive Bayes remains a strong, near-instant baseline that can rival or outperform neural networks on smaller datasets.

---

## Installation Instructions

1. Navigate to the project directory:
   ```bash
   cd email-spam-classifier
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows (PowerShell / CMD)
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run the Application

1. **Train the models** (automatically downloads SpamAssassin corpus & NLTK data if not cached, then saves `tfidf_vectorizer.joblib`, `naive_bayes_model.joblib`, and `mlp_model.joblib`):
   ```bash
   python src/train.py
   ```

2. **Evaluate the models** (generates the performance table, confusion matrices, bar chart, and JSON/text reports under `models/evaluation/`):
   ```bash
   python src/evaluate.py
   ```

3. **Launch the Streamlit dashboard**:
   ```bash
   streamlit run app.py
   ```

---

## Sample Screenshots & Visualizations

The evaluation pipeline generates and embeds the following visualizations directly in the Streamlit dashboard's **Model Comparison & Confusion Matrices** tab:

- **Evaluation Metrics Bar Chart:** `models/evaluation/metrics_comparison.png`
- **Naive Bayes Confusion Matrix:** `models/evaluation/confusion_matrix_naive_bayes.png`
- **MLP Confusion Matrix:** `models/evaluation/confusion_matrix_mlp.png`

---

## Future Enhancements

- Add hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`) for TF-IDF n-grams, Naive Bayes `alpha`, and MLP layer widths.
- Support threshold tuning to adjust the Precision/Recall trade-off for high-security phishing vs. low-false-positive inbox filtering.
- Incorporate email metadata features (header anomalies, sender domain reputation, attachment indicators) alongside TF-IDF text features.
- Add batch CSV upload and classification export inside the Streamlit UI.
- Containerize the application with Docker for one-command deployment.
