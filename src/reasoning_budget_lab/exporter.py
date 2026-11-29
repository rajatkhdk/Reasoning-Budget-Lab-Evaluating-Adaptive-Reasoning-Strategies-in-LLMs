import csv
from pathlib import Path

from reasoning_budget_lab.evaluation import EvaluationRecord

class ResultExporter:
    """Exports expeeriment results and evaluation data to csv."""

    @staticmethod
    def export_csv(
        records: list[EvaluationRecord],
        output_path: str | Path,
    ) -> Path:
        """Save evaluation records to a CSV file."""

        output_path = Path(output_path)

        # Create the output directory if it doesn't exist.
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fieldnames = [
            "experiment_name",
            "question_id",
            "strategy_name",
            "question",
            "expected_answer",
            "generated_answer",
            "normalized_expected",
            "normalized_generated",
            "is_correct",
            "token_count",
            "latency_seconds",
            "finish_reason",
            "token_budget",
        ]

        with output_path.open(
            mode="w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            for record in records:
                result = record.experiment_result

                writer.writerow({
                    "experiment_name": result.experiment_name,
                    "question_id": result.question_id,
                    "strategy_name": result.strategy_name,
                    "question": result.question,
                    "expected_answer": result.expected_answer,
                    "generated_answer": result.generated_answer,
                    "normalized_expected": record.normalized_expected,
                    "normalized_generated": record.normalized_generated,
                    "is_correct": record.is_correct,
                    "token_count": result.token_count,
                    "latency_seconds": result.latency_seconds,
                    "finish_reason": result.finish_reason,
                    "token_budget": result.token_budget,
                })

        return output_path