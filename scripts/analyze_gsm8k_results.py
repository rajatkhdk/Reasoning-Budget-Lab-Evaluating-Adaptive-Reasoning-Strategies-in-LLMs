
from pathlib import Path
import argparse

import pandas as pd


def analyze_results(results_path: str):
    path = Path(results_path)

    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")

    df = pd.read_csv(path)

    required = {
        "strategy_name",
        "token_budget",
        "is_correct",
        "is_complete",
        "token_count",
        "latency_seconds",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Results CSV is missing columns: {sorted(missing)}"
        )

    # CSV files may represent booleans as strings.
    def to_bool(value):
        if isinstance(value, bool):
            return value

        return str(value).strip().lower() in {
            "true", "1", "yes"
        }

    df["is_complete"] = df["is_complete"].apply(to_bool)
    df["is_correct"] = df["is_correct"].apply(to_bool)

    df["token_count"] = pd.to_numeric(
        df["token_count"], errors="coerce"
    )

    df["latency_seconds"] = pd.to_numeric(
        df["latency_seconds"], errors="coerce"
    )

    grouped = []

    for (strategy, budget), group in df.groupby(
        ["strategy_name", "token_budget"],
        sort=True,
    ):
        total = len(group)
        completed = group["is_complete"].sum()
        correct = (
            group["is_correct"] & group["is_complete"]
        ).sum()

        accuracy = (
            correct / completed * 100
            if completed else 0
        )

        completion_rate = (
            completed / total * 100
            if total else 0
        )

        grouped.append({
            "strategy": strategy,
            "token_budget": budget,
            "total_questions": total,
            "completed": int(completed),
            "correct": int(correct),
            "accuracy_percent": round(accuracy, 2),
            "completion_rate_percent": round(
                completion_rate, 2
            ),
            "average_tokens": round(
                group["token_count"].mean(), 2
            ),
            "average_latency_seconds": round(
                group["latency_seconds"].mean(), 3
            ),
        })

    summary = pd.DataFrame(grouped)

    output_path = path.parent / "gsm8k_analysis.csv"
    summary.to_csv(output_path, index=False)

    print("\nGSM8K EXPERIMENT ANALYSIS")
    print("=" * 85)
    print(summary.to_string(index=False))
    print(f"\nSaved analysis to: {output_path}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "results",
        help="Path to the experiment results.csv",
    )

    args = parser.parse_args()
    analyze_results(args.results)
