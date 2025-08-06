# Sentiment Classifier for Movie Reviews
---

## Features

- Uses **GPT-2** (`openai-community/gpt2`) for few-shot classification.
- Clean output: one word, no explanation.
- Built-in prompt engineering with 1 to 3-shot learning.
- Aggregated final sentiment decision based on multiple predictions.

---

## Model

- Model: `openai-community/gpt2`  
- Tokenizer: GPT-2 Tokenizer from Hugging Face  
- Inference is done with temperature-controlled sampling and few-shot prompting.

---

## Installation

1. **Clone the repository** (if applicable) or copy the script.
2. **Install dependencies** from the provided `requirements.txt`:

```bash
pip install -r requirements.txt
```

> Make sure you have **Python 3.9+** and **PyTorch** installed with GPU support (optional but recommended).

---

## Usage

Run the script using:

```bash
python GPT2_Task4.py
```

You'll be prompted to enter a review:

```
Enter a review (or 'q' to quit):
```

Example interaction:

```
Enter a review (or 'q' to quit): This movie was beautifully directed and emotionally powerful.
1-shot: Positive
2-shot: Positive
3-shot: Positive
Final prediction: Positive
```

---

## How It Works

1. **Prompt Building**  
   The model is prompted with a fixed instruction and a few labeled examples.

2. **Few-Shot Inference**  
   It performs inference with 1-shot, 2-shot, and 3-shot settings separately.

3. **Final Decision**  
   The most frequent prediction among the three is returned as the final sentiment.

---


