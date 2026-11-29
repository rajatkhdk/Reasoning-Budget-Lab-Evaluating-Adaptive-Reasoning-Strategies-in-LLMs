import re
from dataclasses import dataclass

from reasoning_budget_lab.runner import ExperimentResult


@dataclass
class EvaluationRecord:
    """Stores the evaluation of one model response."""

    experiment_result : ExperimentResult
    normalized_expected : str
    normalized_generated : str
    is_correct : bool


@dataclass
class EvaluationSummary:
    """Store aggregate evaluation metrics."""

    total_questions : int
    correct_answers : int
    accuracy : float


class Evaluator:
    """Evaluate generated answers using normalized exact match."""

    @staticmethod
    def normalize_answer(answer: str) -> str:
        """Normalize an answer begore comparing it."""

        answer = answer.strip().lower()

        # Use the text after 'Final answer:' when present.
        match = re.search(
            r"final answer\s*:\s*(.*)",
            answer,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if match:
            answer = match.group(1)

        # Remove commas used as thousands separators
        answer = re.sub(r"(?<=\d),(?=|d)", "", answer)

        # Remove punctuation and extra whitespace.
        answer = re.sub(r"[^\w\s.-]", "", answer)
        answer = re.sub(r"\s+", " ", answer)

        return answer.strip()

    def evaluate_result(
        self,
        result: ExperimentResult,
    ) -> EvaluationRecord:
        """Evaluate one experiment result."""

        expected = self.normalize_answer(result.expected_answer)
        generated = self.normalize_answer(result.generated_answer)

        return EvaluationRecord(
            experiment_result=result,
            normalized_expected=expected,
            normalized_generated=generated,
            is_correct=(expected == generated),
        )

    def summarize(
        self,
        records: list[EvaluationRecord],
    ) -> EvaluationSummary:
        """Calculate accuracy across evaluation records."""

        total = len(records)
        correct = sum(record.is_correct for record in records)

        accuracy = correct / total if total > 0 else 0.0

        return EvaluationSummary(
            total_questions=total,
            correct_answers=correct,
            accuracy=accuracy,
        )