"""Run the complete text preprocessing and EDA workflow."""
import argparse
from pathlib import Path
import sys

import pandas as pd

# Allows running as: python src/main.py from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing import clean_text, preprocess_text
from eda import create_eda_outputs


def main():
    parser = argparse.ArgumentParser(description="NLP text preprocessing and EDA")
    parser.add_argument("--input", default="data/sample_reviews.csv",
                        help="CSV file containing text and label columns")
    parser.add_argument("--text-column", default="review")
    parser.add_argument("--label-column", default="sentiment")
    parser.add_argument("--remove-stopwords", action="store_true",
                        help="Optionally remove common stop words")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)
    required = [args.text_column, args.label_column]
    missing_columns = [col for col in required if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required column(s): {missing_columns}")

    initial_rows = len(df)
    df = df.dropna(subset=required).copy()
    df[args.text_column] = df[args.text_column].astype(str).str.strip()
    df = df[df[args.text_column] != ""].copy()
    df = df.drop_duplicates(subset=[args.text_column, args.label_column]).copy()

    df["raw_review"] = df[args.text_column]
    df["clean_review"] = df["raw_review"].apply(clean_text)
    df["tokens"] = df["raw_review"].apply(
        lambda value: preprocess_text(value, remove_stops=args.remove_stopwords)
    )
    df["word_count"] = df["tokens"].apply(len)

    output_dir.mkdir(parents=True, exist_ok=True)
    export = df[["raw_review", "clean_review", "sentiment", "tokens", "word_count"]].copy()
    export["tokens"] = export["tokens"].apply(lambda tokens: " ".join(tokens))
    export.to_csv(output_dir / "cleaned_reviews.csv", index=False)

    summary = create_eda_outputs(df, output_dir)
    print(f"Rows before cleaning: {initial_rows}")
    print(f"Rows after cleaning:  {len(df)}")
    print(f"Rows removed:         {initial_rows - len(df)}")
    print(f"\n{summary}")
    print(f"\nOutputs saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
