from pathlib import Path
import hashlib
from dataclasses import asdict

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
from reasoning_budget_lab.experiment_store import ExperimentStore


# Available reasoning strategies
STRATEGY_OPTIONS = {
    "Direct Answer": DirectAnswerStrategy,
    "Chain of Thought": ChainOfThoughtStrategy,
    "Budget Conscious": BudgetConsciousStrategy,
}


def run_experiment(
    dataset_path: str,
    selected_strategies: list[str],
    token_budgets: list[int],
    max_questions: int,
    experiment_name: str = "Reasoning Budget Experiment",
    model_name: str | None=None,
    api_base_url: str | None=None,
    api_key: str | None=None,
):
    """Execute and persist a uniquely identified experiment."""

    # 1. Validate configuration
    if not selected_strategies:
        raise ValueError("Select at least one strategy.")

    if not token_budgets:
        raise ValueError("Select at least one token budget.")

    if max_questions < 1:
        raise ValueError("Maximum questions must be at least 1.")

    unknown_strategies = (
        set(selected_strategies) - set(STRATEGY_OPTIONS)
    )

    if unknown_strategies:
        raise ValueError(
            f"Unknown strategies: {unknown_strategies}"
        )

    # 2. Initialize experiment store
    store = ExperimentStore()

    config_data = {
        "experiment_name": experiment_name,
        "dataset_path": dataset_path,
        "selected_strategies": selected_strategies,
        "token_budgets": sorted(set(token_budgets)),
        "max_questions": max_questions,
        "model_name": model_name or "Environment default",
        "api_base_url": api_base_url or "Environment default",
        "model_provider": "OpenAI-compatible API",
    }

    experiment_id, experiment_path = (
        store.create_experiment(config_data)
    )

    try:

        # 3. Load dataset
        loader = DatasetLoader()
        questions = loader.load_csv(dataset_path)

        if not questions:
            raise ValueError("Dataset contains no questions.")

        # Identify the exact dataset version used.
        dataset_hash = hashlib.sha256(
            Path(dataset_path).read_bytes()
        ).hexdigest()

        actual_question_count = len(questions)

        print("Questions loaded:", len(questions))

        # 4. Initialize strategies
        strategies = [
            STRATEGY_OPTIONS[name]()
            for name in selected_strategies
        ]

        # 5. Initialize model
        model = OpenAICompatibleModelClient(
            api_key=api_key,
            base_url=api_base_url,
            model_name=model_name,
        )

        resolved_model_name = (
            getattr(model, "model_name", None)
            or getattr(model, "model", None)
            or "Not exposed by model client"
        )

        store.update_experiment(
            experiment_id,
            {
                "dataset_sha256": dataset_hash,
                "actual_question_count": actual_question_count,
                "model_provider": "OpenAI-compatible API",
                "model_client": type(model).__name__,
                "model_name": resolved_model_name,
                "evaluation_method": "Normalized exact match",
                "evaluation_version": "1.0",  
            },
        )

        all_results = []

        # 6. Run experiments
        for budget in sorted(set(token_budgets)):

            print(f"\nRunning budget: {budget}")

            config = ExperimentConfig(
                experiment_name=experiment_name,
                max_questions=max_questions,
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

        # 7. Evaluate responses
        evaluator = Evaluator()

        evaluation_records = [
            evaluator.evaluate_result(result)
            for result in all_results
        ]

        # 8. Calculate metrics
        calculator = MetricsCalculator()

        metrics = calculator.calculate_by_strategy(
            evaluation_records
        )

        # 9. Export individual results
        output_path = experiment_path / "results.csv"

        ResultExporter.export_csv(
            records=evaluation_records,
            output_path=output_path,
        )

        # 10. Prepare summary
        summary = [
            asdict(metric)
            for metric in metrics
        ]

        # 11. Save summary and complete experiment
        store.complete_experiment(
            experiment_id,
            {
                "total_responses": len(evaluation_records),
                "strategy_metrics": summary,
            },
        )

        print("\nExperiment completed:", experiment_id)

        return experiment_id, output_path, metrics

    except Exception as error:

        store.fail_experiment(
            experiment_id,
            str(error),
        )

        raise


# def main():

#     run_experiment(
#         dataset_path="datasets/sample_questions.csv",
#         selected_strategies=list(STRATEGY_OPTIONS.keys()),
#         token_budgets=[32, 128, 256],
#         max_questions=3,
#     )

def main():
    run_experiment(
        dataset_path="datasets/benchmarks/gsm8k_test.csv",
        selected_strategies=[
            "Direct Answer",
            "Chain of Thought",
            "Budget Conscious",
        ],
        token_budgets=[32, 128],
        max_questions=100,
        experiment_name="GSM8K Reasoning Budget Study",
        model_name="qwen/qwen3.8-27b",
        # random_seed=42,
    )


if __name__ == "__main__":
    main()
