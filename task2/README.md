# Sentiment Classifier with Logistic Regression
---

## Features

- Loads preprocessed reviews (`processed_reviews.pkl`).
- Splits data into train/test sets.
- Extracts TF-IDF features.
- Trains a Logistic Regression classifier.
- Evaluates using standard classification metrics.

---

## Installation

Make sure required packages are installed:

```bash
pip install -r requirements.txt
```

---

## Input

- **File:** `processed_reviews.pkl`
- **Expected Columns:**
  - `review` – Preprocessed text.
  - `sentiment` – Target label (`positive` or `negative`).

---

## Usage

Run the script using:

```bash
python Simple_model_Task2.py
```

The script will output model evaluation results including:

- Accuracy
- False Positive Rate (FPR)
- False Negative Rate (FNR)
- Classification report (precision, recall, F1-score)

---

## Model & Training

- **Vectorization:** `TfidfVectorizer` with `max_features=3500`
- **Classifier:** `LogisticRegression` with L2 penalty (`liblinear` solver)
- **Train/Test Split:** 80/20 

---

## Sample Output

```
Accuracy: 0.89
False Positive Rate (FPR): 0.12
False Negative Rate (FNR): 0.10
              precision    recall  f1-score   support

    negative       0.89      0.88      0.89      5000
    positive       0.88      0.89      0.89      5000

    accuracy                           0.89     10000
   macro avg       0.89      0.89      0.89     10000
weighted avg       0.89      0.89      0.89     10000
```

---

