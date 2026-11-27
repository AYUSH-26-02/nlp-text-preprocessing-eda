"""Exploratory analysis and chart generation."""
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def create_eda_outputs(df: pd.DataFrame, output_dir: Path) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "NLP DATASET EXPLORATORY SUMMARY",
        "=" * 34,
        f"Number of records: {len(df)}",
        f"Number of unique labels: {df['sentiment'].nunique()}",
        f"Missing raw reviews: {df['raw_review'].isna().sum()}",
        f"Duplicate raw reviews: {df['raw_review'].duplicated().sum()}",
        "",
        "Review word-count statistics:",
        df["word_count"].describe().to_string(),
        "",
        "Label distribution:",
        df["sentiment"].value_counts().to_string(),
        "",
        f"Vocabulary size: {len(set(token for row in df['tokens'] for token in row))}",
    ]

    # Label distribution
    counts = df["sentiment"].value_counts()
    ax = counts.plot(kind="bar", title="Review Count by Sentiment")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of reviews")
    plt.tight_layout()
    plt.savefig(output_dir / "sentiment_distribution.png", dpi=150)
    plt.close()

    # Review length histogram
    plt.figure()
    plt.hist(df["word_count"], bins=10)
    plt.title("Review Length Distribution")
    plt.xlabel("Words per review")
    plt.ylabel("Number of reviews")
    plt.tight_layout()
    plt.savefig(output_dir / "review_length_distribution.png", dpi=150)
    plt.close()

    # Most frequent tokens
    all_tokens = [token for row in df["tokens"] for token in row]
    top = Counter(all_tokens).most_common(15)
    if top:
        words, frequencies = zip(*top)
        plt.figure(figsize=(9, 5))
        plt.bar(words, frequencies)
        plt.title("Top 15 Most Frequent Tokens")
        plt.xlabel("Token")
        plt.ylabel("Frequency")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / "top_words.png", dpi=150)
        plt.close()

    summary = "\n".join(lines)
    (output_dir / "summary.txt").write_text(summary, encoding="utf-8")
    return summary
