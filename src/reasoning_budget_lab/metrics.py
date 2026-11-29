
from collections import defaultdict
from dataclasses import dataclass

from reasoning_budget_lab.evaluation import EvaluationRecord


@dataclass
class StrategyMetrics:
    """Stores performance metrics for one reasoning strategy."""

    strategy_name: str
    total_questions: int
    correct_answers: int
    accuracy: float
    total_tokens: int
    average_tokens: float
    average_latency_seconds: float


class MetricsCalculator:
    """Calculates and compares metrics across reasoning strategies."""

    def calculate_by_strategy(
        self,
        records: list[EvaluationRecord],
    ) -> list[StrategyMetrics]:
        """Group evaluation records by strategy and calculate metrics."""

        grouped_records = defaultdict(list)

        for record in records:
            strategy_name = record.experiment_result.strategy_name
            grouped_records[strategy_name].append(record)

        strategy_metrics = []

        for strategy_name, strategy_records in grouped_records.items():
            total_questions = len(strategy_records)

            correct_answers = sum(
                record.is_correct
                for record in strategy_records
            )

            total_tokens = sum(
                record.experiment_result.token_count
                for record in strategy_records
            )

            total_latency = sum(
                record.experiment_result.latency_seconds
                for record in strategy_records
            )

            accuracy = (
                correct_answers / total_questions
                if total_questions > 0
                else 0.0
            )

            average_tokens = (
                total_tokens / total_questions
                if total_questions > 0
                else 0.0
            )

            average_latency = (
                total_latency / total_questions
                if total_questions > 0
                else 0.0
            )

            strategy_metrics.append(
                StrategyMetrics(
                    strategy_name=strategy_name,
                    total_questions=total_questions,
                    correct_answers=correct_answers,
                    accuracy=accuracy,
                    total_tokens=total_tokens,
                    average_tokens=average_tokens,
                    average_latency_seconds=average_latency,
                )
            )

        return strategy_metrics
