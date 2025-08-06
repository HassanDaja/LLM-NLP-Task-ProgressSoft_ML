# IMDB Review Preprocessing Script

---

## Features

- Removes HTML tags, emails, URLs, and punctuation.
- Converts text to lowercase.
- Removes English stopwords using NLTK.
- Tokenizes and lemmatizes text using WordNet.
- Outputs a cleaned dataset as a `.pkl` file.

---

## Installation

1. Clone the repository or copy the script.
2. Install required Python libraries:

```bash
pip install -r requirements.txt
```

---

## Input

- **File:** `IMDB Dataset.csv`
- **Expected Columns:** Must contain a `review` column with text data.

---

## Usage

Simply run the script:

```bash
python DataPreprocessing_Task1.py
```

The script will:

1. Download required NLTK resources.
2. Clean each review in the dataset.
3. Save the cleaned data as `processed_reviews.pkl`.

---

## Cleaning Steps

1. **Lowercase**: Converts all text to lowercase.
2. **HTML Tag Removal**: Removes HTML using BeautifulSoup.
3. **Email Removal**: Removes patterns like `example@email.com`.
4. **URL Removal**: Removes links like `http://example.com` or `www.example.com`.
5. **Punctuation Removal**: Strips all standard punctuation.
6. **Stopword Removal**: Eliminates common English stopwords.
7. **Lemmatization**: Reduces words to their base.

---



## 🔍 Example

**Before:**
```html
This movie was AMAZING!!! Best film ever... Visit www.awesome-movie.com for more.
```

**After:**
```
movie amazing best film ever
```

---

