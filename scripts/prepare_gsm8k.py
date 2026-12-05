from pathlib import Path
import re

import pandas as pd
from datasets import load_dataset


def extract_gsm8k_answer(solution: str) -> str:
    """Extract the final numeric answer after GSM8K's #### marker."""
    match = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", solution)

    if not match:
        raise ValueError(
            f"Could not extract GSM8K answer from: {solution[-150]}"
        )

    return match.group(1).replace(",","")

def main():
    print("Downloading GSM8K test split...")

    dataset = load_dataset(
        "openai/gsm8k",
        "main",
        split="test",
    )

    rows = []

    for index, item in enumerate(dataset):
        answer = extract_gsm8k_answer(item["answer"])

        rows.append({
            "question_id": f"gsm8k_test_{index + 1:04d}",
            "question": item["question"].strip(),
            "answer": answer,
        })

    output_directory = Path("datasets/benchmarks")
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / "gsm8k_test.csv"

    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(output_path, index=False)

    print("\nGSM8K preparation complete.")
    print(f"Questions: {len(dataframe)}")
    print(f"Output: {output_path}")

    print("\nPreview:")
    print(dataframe.head(5).to_string(index=False))

    print("\nAnswer extraction check:")
    print(dataframe["answer"].head(10).tolist())


if __name__ == "__main__":
    main()