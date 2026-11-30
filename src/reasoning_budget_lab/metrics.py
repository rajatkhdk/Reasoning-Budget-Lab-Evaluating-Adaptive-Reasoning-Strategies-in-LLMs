
from collections import defaultdict
from dataclasses import dataclass

from reasoning_budget_lab.evaluation import EvaluationRecord


@dataclass
class StrategyMetrics:
    """Performance metrics for one reasoning strategy and budget."""

    strategy_name: str
    token_budget: int
    total_questions: int
    correct_answers: int
    accuracy: float
    total_tokens: int
    average_tokens: float
    average_latency_seconds: float
    evaluated_questions: int
    incomplete_responses: int


class MetricsCalculator:
    """Calculate performance metrics across reasoning strategies."""

    def calculate_by_strategy(
        self,
        records: list[EvaluationRecord],
    ) -> list[StrategyMetrics]:

        groups = defaultdict(list)

        for record in records:
            result = record.experiment_result
            key = (result.strategy_name, result.token_budget)
            groups[key].append(record)

        metrics = []

        for (strategy_name, token_budget), group in groups.items():

            total = len(group)

            completed = [
                record for record in group
                if record.is_complete
            ]

            correct = sum(
                record.is_correct
                for record in completed
            )

            incomplete = total - len(completed)

            total_tokens = sum(
                record.experiment_result.token_count
                for record in group
            )

            total_latency = sum(
                record.experiment_result.latency_seconds
                for record in group
            )

            evaluated = len(completed)

            accuracy = (
                correct / evaluated
                if evaluated
                else 0.0
            )

            average_tokens = (
                total_tokens / total
                if total
                else 0.0
            )

            average_latency = (
                total_latency / total
                if total
                else 0.0
            )

            metrics.append(
                StrategyMetrics(
                    strategy_name=strategy_name,
                    token_budget=token_budget,
                    total_questions=total,
                    correct_answers=correct,
                    accuracy=accuracy,
                    total_tokens=total_tokens,
                    average_tokens=average_tokens,
                    average_latency_seconds=average_latency,
                    evaluated_questions=evaluated,
                    incomplete_responses=incomplete,
                )
            )

        return metrics
