from reasoning_budget_lab.config import ExperimentConfig
from reasoning_budget_lab.dataset import DatasetLoader
from reasoning_budget_lab.models import OpenAICompatibleModelClient

from reasoning_budget_lab.prompts import (
    DirectAnswerStrategy,
    ChainOfThoughtStrategy,
    BudgetConsciousStrategy,
)

from reasoning_budget_lab.runner import ExperimentRunner
from reasoning_budget_lab.evaluation import Evaluator
from reasoning_budget_lab.exporter import ResultExporter
from reasoning_budget_lab.metrics import MetricsCalculator


def main():

    # 1. Load dataset
    loader = DatasetLoader()
    questions = loader.load_csv("datasets/sample_questions.csv")

    print("Questions loaded:", len(questions))

    # 2. Define strategies
    strategies = [
        DirectAnswerStrategy(),
        ChainOfThoughtStrategy(),
        BudgetConsciousStrategy(),
    ]

    # 3. Define token budgets
    token_budgets = [32, 128, 256]

    # 4. Initialize model
    model = OpenAICompatibleModelClient()

    all_results = []

    # 5. Run experiments at each budget
    for budget in token_budgets:

        print(f"\nRunning experiment with budget: {budget}")

        config = ExperimentConfig(
            experiment_name=f"Grok Budget Experiment {budget}",
            max_questions=3,
            max_new_tokens=budget,
        )

        runner = ExperimentRunner(
            model_client=model,
            config=config,
        )

        results = runner.run_experiment(
            questions=questions,
            strategies=strategies,
        )

        all_results.extend(results)

        print(f"Completed budget: {budget}")

    # 6. Evaluate all results
    evaluator = Evaluator()

    evaluation_records = [
        evaluator.evaluate_result(result)
        for result in all_results
    ]

    # 7. Calculate metrics
    calculator = MetricsCalculator()

    metrics = calculator.calculate_by_strategy(
        evaluation_records
    )

    print("\n========== EXPERIMENT RESULTS ==========")

    for metric in metrics:

        print(f"\nStrategy: {metric.strategy_name}")
        print(f"Token budget: {metric.token_budget}")
        print(f"Accuracy: {metric.accuracy:.2%}")
        print(
            f"Correct: {metric.correct_answers}/"
            f"{metric.total_questions}"
        )
        print(f"Average tokens: {metric.average_tokens:.2f}")
        print(
            f"Average latency: "
            f"{metric.average_latency_seconds:.2f} seconds"
        )

    # 8. Export results
    exporter = ResultExporter()

    saved_path = exporter.export_csv(
        records=evaluation_records,
        output_path="results/grok_budget_comparison.csv",
    )

    print("\nResults exported to:", saved_path)


if __name__ == "__main__":
    main()