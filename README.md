# NLP Text Preprocessing and Exploratory Data Analysis

**Author:** Ayush Verma

A beginner-friendly, reproducible Python project demonstrating text cleaning, normalization, tokenization, stop-word handling, lemmatization (optional), and exploratory data analysis for sentiment-labelled text.

## Project objectives

- Inspect a text dataset and identify missing values and duplicate records.
- Clean HTML tags, URLs, extra whitespace, and inconsistent casing.
- Tokenize text and optionally remove stop words while retaining negations.
- Calculate document-length and vocabulary statistics.
- Generate charts for sentiment distribution, review lengths, and frequent terms.
- Export a cleaned dataset and EDA outputs for further NLP modelling.

## Dataset

The repository includes a small generic sample dataset at `data/sample_reviews.csv` so the project can be run immediately.

For a larger real-world experiment, use the **IMDb Large Movie Review Dataset** from the Stanford AI Lab:

<https://ai.stanford.edu/~amaas/data/sentiment/>

Download and extract it. The script can read a CSV with columns named `review` and `sentiment`. If using the original IMDb folder structure, first convert its `.txt` files into a CSV with those two columns (one review per row).

## Setup

Python 3.9 or later is recommended.

```bash
# 1. Clone the repository
git clone https://github.com/YOUR-USERNAME/nlp-text-preprocessing-eda.git
cd nlp-text-preprocessing-eda

# 2. Create and activate a virtual environment (optional but recommended)
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

## Run the project

```bash
python src/main.py
```

By default, the script uses `data/sample_reviews.csv` and writes results to `outputs/`.

To use your own CSV:

```bash
python src/main.py --input path/to/reviews.csv --text-column review --label-column sentiment
```

Optional processing flags:

```bash
python src/main.py --remove-stopwords
```

Stop-word removal is optional. Negation words such as `not`, `no`, and `never` are deliberately retained because they can change sentiment.

## Output files

After running, check the `outputs/` directory:

- `cleaned_reviews.csv` — original text, cleaned text, tokens, and word counts.
- `summary.txt` — dataset quality and descriptive statistics.
- `sentiment_distribution.png` — class distribution chart.
- `review_length_distribution.png` — review length histogram.
- `top_words.png` — most frequent terms chart.

## Workflow

1. Load and inspect the dataset.
2. Remove records with missing text or labels and exact duplicate rows.
3. Preserve original text in `raw_review`.
4. Remove HTML tags and URLs; normalize whitespace and lowercase text.
5. Tokenize into words using a simple regular-expression tokenizer.
6. Optionally remove common English stop words while preserving negations.
7. Calculate word counts and vocabulary size.
8. Generate EDA summaries and visualizations.
9. Export the processed data.

## Important methodology notes

- Keep the raw text so preprocessing decisions can be reviewed.
- Do not replace missing reviews with invented text.
- Do not remove negations during sentiment analysis.
- Inspect very short and very long documents instead of deleting them automatically.
- For transformer models, use the tokenizer supplied by the selected model; manual stop-word removal is usually unnecessary.
- Split data before fitting learned feature transformations to avoid data leakage.
- This project is an educational preprocessing and EDA baseline, not a trained sentiment classifier.

## Repository structure

```text
nlp-text-preprocessing-eda/
├── data/
│   └── sample_reviews.csv
├── outputs/
│   └── .gitkeep
├── src/
│   ├── preprocessing.py
│   ├── eda.py
│   └── main.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Author

**Ayush Verma**
