
# Reasoning Budget Lab

Reasoning Budget Lab (RBL) is an interactive platform for experimenting with and evaluating different LLM reasoning strategies under different output-token budgets.

The project aims to make it easier to compare the relationship between reasoning strategy, response quality, token consumption, and execution time.

## 1. Project Objectives

The main objectives are to:

- Compare different LLM reasoning strategies.
- Evaluate model responses using normalized answer matching.
- Investigate how output-token budgets affect response quality.
- Support custom datasets and benchmark datasets.
- Record experiments for reproducibility.
- Visualize and compare experimental results.

## 2. Reasoning Strategies

The platform currently supports three strategies.

| Strategy | Description |
|---|---|
| Direct Answer | Requests a concise answer without an explicit reasoning process. |
| Chain of Thought | Encourages the model to work through the problem before answering. |
| Budget Conscious | Encourages the model to solve the problem within a limited output budget. |

## 3. Token Budgets

Experiments can compare different maximum output-token limits.

Current example budgets:

- 32 tokens
- 128 tokens
- 256 tokens

These limits are passed to the model API as maximum generated output tokens. They should not be interpreted as a direct measurement of the model's internal reasoning computation.

## 4. Technology Stack

- Python 3.12
- Streamlit
- Pandas
- Plotly
- OpenAI-compatible model API
- Hugging Face Datasets
- Pytest
- uv

## 5. Project Structure

```text
Reasoning_Budget_Lab/
│
├── reasoning_budget_lab/
│   ├── config.py
│   ├── data.py
│   ├── dataset.py
│   ├── evaluation.py
│   ├── experiment_store.py
│   ├── exporter.py
│   ├── metrics.py
│   ├── models.py
│   ├── prompts.py
│   ├── runner.py
│   └── sampling.py
│
├── datasets/
│   ├── sample_questions.csv
│   └── benchmarks/
│       └── gsm8k_test.csv
│
├── scripts/
│   └── prepare_gsm8k.py
│
├── tests/
│   ├── test_config.py
│   ├── test_runner.py
│   ├── test_sampling.py
│   └── test_benchmark.py
│
├── app.py
├── run_real_experiments.py
├── README.md
├── .env
├── .env.example
├── .gitignore
└── pyproject.toml
```

## 6. Installation

### Prerequisites

- Python 3.12
- uv package manager
- API access to an OpenAI-compatible language model

### Install dependencies

Clone the repository:

```bash
git clone https://github.com/rajatkhdk/Reasoning-Budget-Lab-Evaluating-Adaptive-Reasoning-Strategies-in-LLMs
cd Reasoning_Budget_Lab
```

Install the project dependencies:

```bash
uv sync
```

If you are setting up the project dependencies individually, ensure the following packages are installed:

```bash
uv add streamlit pandas plotly openai datasets
uv add --dev pytest
```

### Configure the API

Create a `.env` file in the project root.

Add the API credentials and model configuration using the environment variable names expected by `reasoning_budget_lab/models.py`.

Do not commit your `.env` file or expose API credentials.

## 7. Running the Application

Start the Streamlit application:

```bash
uv run streamlit run app.py
```

The application provides an interface for configuring experiments, selecting datasets, choosing reasoning strategies, setting token budgets, and reviewing experimental results.

## 8. Running Experiments

Experiments can also be executed independently of the dashboard:

```bash
uv run python run_real_experiments.py
```

The experiment runner supports:

- Dataset selection
- Strategy selection
- Multiple output-token budgets
- Maximum question count
- Model configuration
- Reproducible question sampling

The default random seed is 42.

The same dataset, question limit, and seed produce the same selected question subset, provided the dataset order remains unchanged.

## 9. Benchmark Dataset

The project supports custom CSV datasets and the GSM8K mathematical reasoning benchmark.

The expected CSV structure is:

| Column | Description |
|---|---|
| question_id | Unique question identifier |
| question | Input question |
| answer | Expected answer |

### Prepare GSM8K

Run:

```bash
uv run python scripts/prepare_gsm8k.py
```

This downloads the GSM8K test split and prepares:

```text
datasets/benchmarks/gsm8k_test.csv
```

The preparation script extracts the final numeric answer from the GSM8K solution.

## 10. Evaluation

The evaluation pipeline compares generated answers with expected answers.

It includes:

- Answer extraction
- Answer normalization
- Exact-match evaluation
- Incomplete-response detection
- Accuracy calculation
- Token consumption tracking
- Response latency tracking

For numeric answers, normalization handles common formatting differences such as thousands separators.

Responses identified as incomplete are excluded from the completed-response accuracy denominator.

## 11. Reproducibility

Each experiment records relevant configuration and dataset information, including:

- Experiment name
- Dataset path
- Dataset SHA-256 fingerprint
- Selected strategies
- Token budgets
- Model information
- Random seed
- Selected question IDs
- Evaluation configuration

This information helps identify the exact dataset and question subset used in an experiment.

Reproducible question selection does not guarantee identical model outputs: hosted model behavior, model versions, and API-side generation settings may change.

## 12. Testing

The project uses Pytest for automated testing.

Run the complete test suite:

```bash
uv run pytest -v
```

Run individual test modules:

```bash
uv run pytest tests/test_config.py -v
uv run pytest tests/test_sampling.py -v
uv run pytest tests/test_runner.py -v
uv run pytest tests/test_benchmark.py -v
```

The automated tests cover:

- Experiment configuration validation
- Reproducible question sampling
- Experiment runner behavior using a mock model
- GSM8K CSV structure and answer validation

These tests do not require real API calls.

## 13. Current Scope and Limitations

- Model responses depend on the selected hosted API and model.
- Output-token budgets limit generated response length, not necessarily internal reasoning computation.
- Exact-match evaluation may not recognize semantically equivalent answers with different wording.
- API latency and output-token counts may vary between repeated runs.
- Estimated or reported token consumption should not automatically be interpreted as monetary API cost.
- Benchmark results depend on the selected dataset, sampling configuration, and evaluation method.

## 14. Future Improvements

Potential extensions include:

- API cost estimation and cost-per-correct-answer analysis
- Accuracy versus token-consumption analysis
- Pareto-frontier visualization
- Repeated-run statistical comparisons
- Improved semantic answer evaluation
- More benchmark datasets
- Model-to-model comparison
- Exportable research reports

## 15. Research Direction

The project provides a practical foundation for studying efficient LLM reasoning.

Its central question is:

**How do different reasoning strategies and output-token budgets influence answer quality, token consumption, and response efficiency?**
