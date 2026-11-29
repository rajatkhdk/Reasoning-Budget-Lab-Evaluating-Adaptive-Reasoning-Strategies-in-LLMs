
from reasoning_budget_lab.config import ExperimentConfig
from reasoning_budget_lab.dataset import DatasetLoader
from reasoning_budget_lab.models import OpenAICompatibleModelClient
from reasoning_budget_lab.prompts import DirectAnswerStrategy
from reasoning_budget_lab.runner import ExperimentRunner
from reasoning_budget_lab.evaluation import Evaluator
from reasoning_budget_lab.exporter import ResultExporter
from reasoning_budget_lab.metrics import MetricsCalculator


def main():
    # 1. Load dataset
    loader = DatasetLoader()

    questions = loader.load_csv(
        "datasets/sample_questions.csv"
    )

    print("Questions loaded:", len(questions))

    # 2. Configure experiment
    config = ExperimentConfig(
        experiment_name="Grok Dataset Test",
        max_questions=3,
        max_new_tokens=128,
    )

    # 3. Initialize Grok
    model = OpenAICompatibleModelClient()

    # 4. Initialize experiment runner
    runner = ExperimentRunner(
        model_client=model,
        config=config,
    )

    # 5. Select reasoning strategy
    strategies = [
        DirectAnswerStrategy(),
    ]

    # 6. Run experiment
    results = runner.run_experiment(
        questions=questions,
        strategies=strategies,
    )

    print("\nExperiment completed!")
    print("Total responses:", len(results))

    # 7. Evaluate responses
    evaluator = Evaluator()

    evaluation_records = [
        evaluator.evaluate_result(result)
        for result in results
    ]

    # 8. Calculate metrics
    calculator = MetricsCalculator()

    metrics = calculator.calculate_by_strategy(
        evaluation_records
    )

    print("\nStrategy performance:")

    for metric in metrics:
        print(f"\nStrategy: {metric.strategy_name}")
        print(f"Accuracy: {metric.accuracy:.2%}")
        print(f"Correct: {metric.correct_answers}/{metric.total_questions}")
        print(f"Total tokens: {metric.total_tokens}")
        print(f"Average tokens: {metric.average_tokens:.2f}")
        print(
            f"Average latency: "
            f"{metric.average_latency_seconds:.2f} seconds"
        )

    # 9. Export results
    exporter = ResultExporter()

    saved_path = exporter.export_csv(
        records=evaluation_records,
        output_path="results/grok_dataset_results.csv",
    )

    print("\nResults exported to:", saved_path)


if __name__ == "__main__":
    main()
