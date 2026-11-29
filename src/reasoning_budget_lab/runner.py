from dataclasses import dataclass
from reasoning_budget_lab.models import ModelClient
from reasoning_budget_lab.prompts import ReasoningStrategy
from reasoning_budget_lab.data import Question
from reasoning_budget_lab.config import ExperimentConfig
from collections.abc import Sequence


@dataclass
class ExperimentResult:
    """Stores results of running one question."""

    experiment_name : str
    question_id : str
    strategy_name : str
    question : str
    expected_answer : str
    generated_answer : str
    token_count : int
    latency_seconds : float
    token_budget: int
    finish_reason: str = "unknown"


class ExperimentRunner:
    """Runs questions using a model and a reasoning strategy."""

    def __init__(self, model_client: ModelClient, config: ExperimentConfig):
        self.model_client = model_client
        self.config = config

    def run_question(self, question: Question, strategy: ReasoningStrategy) -> ExperimentResult:
        """Run one question using the selected strategy."""

        prompt = strategy.build_prompt(question)
        response = self.model_client.generate(prompt=prompt, max_new_tokens=self.config.max_new_tokens)

        return ExperimentResult(
            experiment_name=self.config.experiment_name,
            question_id=question.question_id,
            strategy_name=strategy.name,
            question=question.question,
            expected_answer=question.answer,
            generated_answer=response.text,
            token_count=response.token_count,
            latency_seconds=response.latency_seconds,
            finish_reason=response.finish_reason,
            token_budget=self.config.max_new_tokens,
        )

    def run_experiment(self, questions: Sequence[Question], strategies: Sequence[ReasoningStrategy]) -> list[ExperimentResult]:
        """Run multiple questions using multiple strategies."""

        selected_questions = questions[:self.config.max_questions]

        results = []

        for strategy in strategies:
            for question in selected_questions:
                result = self.run_question(question=question, strategy=strategy)
                results.append(result)
        return results