from abc import ABC, abstractmethod
from reasoning_budget_lab.data import Question


class ReasoningStrategy(ABC):
    """Base class for different reasoning strategies."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the strategy name."""
        raise NotImplementedError

    @abstractmethod
    def build_prompt(self, question: Question) -> str:
        """Build the prompt for the given question."""
        raise NotImplementedError

class DirectAnswerStrategy(ReasoningStrategy):
    """Ask the model to provide a direct answer."""

    @property
    def name(self) -> str:
        return "Direct Answer"

    def build_prompt(self, question: Question) -> str:
        return (
            f"Question: {question.question}\n"
            "Solve the problem and provide only the final answer."
        )

class ChainOfThoughtStrategy(ReasoningStrategy):
    """Ask the model to reason step by step."""

    @property
    def name(self) -> str:
        return "Chain_of_thought"

    def build_prompt(self, question: Question) -> str:
        return (
            f"Question: {question.question}\n"
            "Think through the problem step by step."
            "End with 'Final answer: <answer>'."
        )


class BudgetConsciousStrategy(ReasoningStrategy):
    @property
    def name(self) -> str:
        return "budget_conscious"

    def build_prompt(self, question: Question) -> str:
        return (
            f"Question: {question.question}\n"
            "Solve this problem efficiently."
            "Use only a brief explanation with the minimum necessary steps."
            "Avoid unnecessary details."
            "End with 'Final answer: <answer>'."
        )