
from reasoning_budget_lab.evaluation import Evaluator

evaluator = Evaluator()

test_cases = [
    ("1000", "1,000", "1000"),
    ("42", "The answer is 42.", "42"),
    ("42", "Final answer: 42", "42"),
    ("42", "#### 42", "42"),
    ("42", r"\boxed{42}", "42"),
    ("Paris", "Paris.", "paris"),
]

print("EVALUATOR TESTS")
print("-" * 50)

for expected, generated, expected_normalized in test_cases:

    extracted = evaluator.extract_answer(generated)
    normalized = evaluator.normalize_answer(extracted)

    passed = normalized == expected_normalized

    print(
        f"{'PASS' if passed else 'FAIL'} | "
        f"Expected: {expected} | "
        f"Generated: {generated} | "
        f"Normalized: {normalized}"
    )
