from reasoning_budget_lab.data import Question
from reasoning_budget_lab.prompts import (
    DirectAnswerStrategy, 
    ChainOfThoughtStrategy
    )
from reasoning_budget_lab.cli import main
from reasoning_budget_lab.config import ExperimentConfig


question = Question(
    question_id="001",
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