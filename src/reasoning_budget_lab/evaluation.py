
import re
from decimal import Decimal, InvalidOperation
from dataclasses import dataclass

from reasoning_budget_lab.runner import ExperimentResult


@dataclass
class EvaluationRecord:
    """Stores the evaluation of one model response."""

    experiment_result: ExperimentResult
    normalized_expected: str
    normalized_generated: str
    is_correct: bool
    evaluation_status: str
    is_complete: bool
    extracted_answer: str


@dataclass
class EvaluationSummary:
    """Stores aggregate evaluation metrics."""

    total_questions: int
    correct_answers: int
    accuracy: float


class Evaluator:
    """Evaluate responses using normalized exact match."""

    INCOMPLETE_FINISH_REASONS = {
        "length",
        "max_tokens",
        "max_output_tokens",
    }

    @staticmethod
    def extract_answer(response: str) -> str:
        """
        Extract an explicitly marked final answer when available.
        Otherwise, use the complete response.
        """

        response = str(response or "").strip()

        # GSM8K-style answer marker: #### 42
        match = re.search(
            r"####\s*(.+)",
            response,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).strip().splitlines()[0]

        # Explicit final answer marker.
        match = re.search(
            r"(?:final\s+answer|answer)\s*:\s*(.+)",
            response,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).strip().splitlines()[0]

        # LaTeX boxed answer, e.g. \boxed{42}
        boxed_matches = re.findall(
            r"\\boxed\{([^{}]+)\}",
            response,
        )
        if boxed_matches:
            return boxed_matches[-1].strip()

        # Natural-language answer marker.
        matches = re.findall(
            r"(?:the\s+)?answer\s+is\s+(.+?)(?:[.!?\n]|$)",
            response,
            flags=re.IGNORECASE,
        )
        if matches:
            return matches[-1].strip()

        return response

    @staticmethod
    def normalize_answer(answer: str) -> str:
        """Normalize text and numerical answers for comparison."""

        answer = str(answer or "").strip().lower()

        # Remove commas used as thousands separators.
        answer = re.sub(r"(?<=\d),(?=\d)", "", answer)

        # Normalize simple numerical values.
        try:
            numeric_value = Decimal(answer)

            if numeric_value.is_finite():
                normalized_number = format(
                    numeric_value.normalize(),
                    "f",
                )

                if "." in normalized_number:
                    normalized_number = normalized_number.rstrip("0").rstrip(".")

                return normalized_number

        except (InvalidOperation, ValueError):
            pass

        # Normalize ordinary text.
        answer = re.sub(r"[^\w\s-]", "", answer)
        answer = re.sub(r"\s+", " ", answer)

        return answer.strip()

    def evaluate_result(
        self,
        result: ExperimentResult,
    ) -> EvaluationRecord:
        """Evaluate one experiment result."""

        expected = self.normalize_answer(
            result.expected_answer
        )

        extracted = self.extract_answer(
            result.generated_answer
        )

        generated = self.normalize_answer(extracted)

        finish_reason = str(
            result.finish_reason or "unknown"
        ).lower()

        response_is_empty = not str(
            result.generated_answer or ""
        ).strip()

        is_complete = (
            not response_is_empty
            and finish_reason not in self.INCOMPLETE_FINISH_REASONS
        )

        if not is_complete:
            status = "incomplete"
            is_correct = False

        else:
            is_correct = expected == generated
            status = "correct" if is_correct else "incorrect"

        return EvaluationRecord(
            experiment_result=result,
            normalized_expected=expected,
            normalized_generated=generated,
            is_correct=is_correct,
            evaluation_status=status,
            is_complete=is_complete,
            extracted_answer=extracted,
        )

    def summarize(
        self,
        records: list[EvaluationRecord],
    ) -> EvaluationSummary:
        """Calculate accuracy across evaluation records."""

        total = len(records)

        completed = [
            record for record in records
            if record.is_complete
        ]

        correct = sum(
            record.is_correct for record in completed
        )

        accuracy = (
            correct / len(completed)
            if completed
            else 0.0
        )

        return EvaluationSummary(
            total_questions=total,
            correct_answers=correct,
            accuracy=accuracy,
        )
