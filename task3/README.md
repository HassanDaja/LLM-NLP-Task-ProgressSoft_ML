# Sentiment Classifier using BERT + LSTM  
---

## Features

- Uses **DistilBERT** for generating sentence embeddings.
- Passes embeddings to an **LSTM model** for classification.
- Supports both **processed** and **original** datasets.
- Outputs **accuracy**, **precision**, **recall**, **F1-score**, **FPR**, and **FNR**.
- Automatically saves best models using **EarlyStopping** and **ModelCheckpoint**.

---

## Model

- **Embedding model**: `distilbert-base-uncased` (Hugging Face Transformers)  
- **Classifier model**: LSTM with dropout and a dense sigmoid output  
- **Tokenization**: DistilBERT tokenizer  
- **Sequence Length**: 128  
- **Input shape to LSTM**: (1, 768)

---

## Installation

1. **Clone the repository** or copy the script.
2. **Install dependencies** using the provided `requirements.txt`:

```bash
pip install -r requirements.txt
```

> Make sure you have **Python 3.9+** and **TensorFlow 2.x** installed with GPU support (recommended for BERT embedding extraction).

---

## Usage

Run the script with:

```bash
python LSTM-Task3.py
```

> It processes both the pickled and original datasets and evaluates performance on each.

---

## Output Example

```
--- Training on pickle_dataset (BERT embeddings + LSTM) ---
Epoch 1/6 ...
...
pickle_dataset test results -> acc: 0.8750, prec: 0.8613, rec: 0.8900, f1: 0.8754

=== PICKLE DATASET RESULTS ===
Precision: 0.8613
Recall:    0.8900
F1-Score:  0.8754
FPR:       0.1220
FNR:       0.1100

=== CSV DATASET RESULTS ===
Precision: 0.8448
Recall:    0.8621
F1-Score:  0.8533
FPR:       0.1387
FNR:       0.1379
```

---


