from reasoning_budget_lab.data import Question
from reasoning_budget_lab.prompts import (
    DirectAnswerStrategy, 
    ChainOfThoughtStrategy
    )
from reasoning_budget_lab.cli import main
from reasoning_budget_lab.config import ExperimentConfig
from reasoning_budget_lab.runner import ExperimentRunner
from reasoning_budget_lab.models import ModelClient, ModelResponse
from reasoning_budget_lab.evaluation import Evaluator
from reasoning_budget_lab.exporter import ResultExporter
from reasoning_budget_lab.metrics import MetricsCalculator


class FakeModelClient(ModelClient):
    """A model client that returns a fixed response for testing."""

    def generate(self, prompt: str, max_new_tokens: int = 256) -> ModelResponse:
        print("\nPrompt sent to a model:")
        print(prompt)

        return ModelResponse(
            text="Final answer: 12",
            token_count=10,
            latency_seconds=0.25,
            )


question = Question(
    question_id="q1",
    question="What is 5 + 7?",
    answer="12"
)

strategies = [
    DirectAnswerStrategy(), 
    ChainOfThoughtStrategy()
    ]

for strategy in strategies:
    print(f"\nStrategy: {strategy.name}")
    print(strategy.build_prompt(question))


config = ExperimentConfig(
    experiment_name="GSM8K Baseline",
    max_questions=50,
    max_new_tokens=256,
)

print("\nExperiment configuration:")
print(config)

model = FakeModelClient()

runner = ExperimentRunner(model_client=model, config=config)

strategy = DirectAnswerStrategy()

result = runner.run_question(question=question, strategy=strategy)

print("\nExperiment result:")
print(result)


questions = [
    Question(
        question_id="q1",
        question="What is 3 + 5?",
        answer="8",
    ),
    Question(
        question_id="q2",
        question="What is 16 - 4?",
        answer="12",
    ),
    Question(
        question_id="q3",
        question="What is 6 * 7?",
        answer="42",
    ),
]

strategies = [
    DirectAnswerStrategy(),
    ChainOfThoughtStrategy(),
]

results = runner.run_experiment(
    questions=questions,
    strategies=strategies,
)

print("\nTotal experiment results:", len(results))

for result in results:
    print(
        result.strategy_name,
        result.question_id,
        result.generated_answer,
    )


evaluator = Evaluator()

evaluation_records = [
    evaluator.evaluate_result(result)
    for result in results
]

summary = evaluator.summarize(evaluation_records)

print("\nEvaluation summary:")
print("Total questions:", summary.total_questions)
print("Correct answers:", summary.correct_answers)
print(f"Accuracy:, {summary.accuracy:.2%}")

exporter = ResultExporter()

saved_path = exporter.export_csv(
    records=evaluation_records,
    output_path="results/experiment_results.csv",
)

print("\nResults saved to:", saved_path)


metrics_calculator = MetricsCalculator()

strategy_metrics = metrics_calculator.calculate_by_strategy(
    evaluation_records
)

print("\nStrategy comparison:")

for metric in strategy_metrics:
    print(f"\nStrategy: {metric.strategy_name}")
    print(f"Accuracy: {metric.accuracy:.2%}")
    print(f"Correct: {metric.correct_answers}/{metric.total_questions}")
    print(f"Total tokens: {metric.total_tokens}")
    print(f"Average tokens: {metric.average_tokens:.2f}")
    print(
        "Average latency: "
        f"{metric.average_latency_seconds:.3f} seconds"
    )
