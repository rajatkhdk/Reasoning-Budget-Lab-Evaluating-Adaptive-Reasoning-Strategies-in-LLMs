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

    # def run_experiment(self, questions: Sequence[Question], strategies: Sequence[ReasoningStrategy]) -> list[ExperimentResult]:
    #     """Run multiple questions using multiple strategies."""

    #     selected_questions = questions[:self.config.max_questions]

    #     results = []

    #     for strategy in strategies:
    #         for question in selected_questions:
    #             result = self.run_question(question=question, strategy=strategy)
    #             results.append(result)
    #     return results


    def run_experiment(
        self,
        questions: Sequence[Question],
        strategies: Sequence[ReasoningStrategy],
    ) -> list[ExperimentResult]:
        """Run questions and display live experiment progress."""

        selected_questions = questions[:self.config.max_questions]

        total_requests = len(selected_questions) * len(strategies)
        completed_requests = 0

        results = []

        print(
            f"\nStarting {total_requests} requests "
            f"(budget: {self.config.max_new_tokens})",
            flush=True,
        )

        for strategy in strategies:
            print(
                f"\nStrategy: {strategy.name}",
                flush=True,
            )

            for question in selected_questions:
                print(
                    f"[{completed_requests + 1}/{total_requests}] "
                    f"Processing {question.question_id}...",
                    flush=True,
                )

                result = self.run_question(
                    question=question,
                    strategy=strategy,
                )

                results.append(result)
                completed_requests += 1

                print(
                    f"[{completed_requests}/{total_requests}] "
                    f"Completed | "
                    f"Tokens: {result.token_count} | "
                    f"Latency: {result.latency_seconds:.2f}s | "
                    f"Finish: {result.finish_reason}",
                    flush=True,
                )

        print(
            f"\nBudget {self.config.max_new_tokens} completed. "
            f"{completed_requests}/{total_requests} requests finished.",
            flush=True,
        )

        return results
