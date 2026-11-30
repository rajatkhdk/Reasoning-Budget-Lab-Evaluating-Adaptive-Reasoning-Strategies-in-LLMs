from pathlib import Path
import re

import pandas as pd
import plotly.express as px
import streamlit as st

from run_real_experiment import (
    run_experiment,
    STRATEGY_OPTIONS,
)

from reasoning_budget_lab.experiment_store import ExperimentStore

import os
from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Reasoning Budget Lab",
    page_icon="🧠",
    layout="wide",
)




# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_results(file_path):
    df = pd.read_csv(file_path)

    required_columns = {
        "strategy_name",
        "token_budget",
        "token_count",
        "latency_seconds",
        "is_correct",
        "question_id",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")

    df["is_correct"] = (
        df["is_correct"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
    )

    if "is_complete" in df.columns:
        df["is_complete"] = (
            df["is_complete"]
            .astype(str)
            .str.lower()
            .map({"true": True, "false": False})
        )
    else:
        # Backward compatibility with older experiment CSVs.
        df["is_complete"] = True

    df["is_complete"] = df["is_complete"].fillna(False)

    df["token_budget"] = pd.to_numeric(
        df["token_budget"], errors="coerce"
    )

    df["token_count"] = pd.to_numeric(
        df["token_count"], errors="coerce"
    )

    df["latency_seconds"] = pd.to_numeric(
        df["latency_seconds"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "strategy_name",
            "token_budget",
            "token_count",
            "latency_seconds",
            "is_correct",
        ]
    )

    return df


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("🧠 Reasoning Budget Lab")

st.markdown(
    """
    Compare LLM reasoning strategies under different output-token
    budgets. Analyze accuracy, token consumption, and response latency.
    """
)

st.divider()



# --------------------------------------------------
# DATASET MANAGER
# --------------------------------------------------

st.header("Dataset Manager")

st.write(
    "Upload your own question-answer CSV dataset. "
    "The application will validate and preview it before saving."
)

uploaded_dataset = st.file_uploader(
    "Upload a CSV dataset",
    type=["csv"],
    help="Required columns: question_id, question, answer",
)

if uploaded_dataset is not None:

    try:
        uploaded_df = pd.read_csv(uploaded_dataset)

        required_columns = {
            "question_id",
            "question",
            "answer",
        }

        missing_columns = required_columns - set(uploaded_df.columns)

        if missing_columns:
            st.error(
                f"Missing required columns: {missing_columns}"
            )

        elif uploaded_df.empty:
            st.error("The uploaded CSV contains no questions.")

        else:
            # Check for missing or blank values.
            required_data = uploaded_df[
                ["question_id", "question", "answer"]
            ]

            missing_data = (
                required_data.isna()
                | required_data.astype(str).apply(
                    lambda column: column.str.strip() == ""
                )
            )

            invalid_rows = missing_data.any(axis=1).sum()

            if invalid_rows > 0:
                st.error(
                    f"Found {invalid_rows} rows with missing "
                    "question IDs, questions, or answers."
                )

            else:
                st.success("Dataset validation successful!")

                # Dataset summary
                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Questions",
                    len(uploaded_df),
                )

                col2.metric(
                    "Total Columns",
                    len(uploaded_df.columns),
                )

                col3.metric(
                    "Duplicate IDs",
                    uploaded_df["question_id"].duplicated().sum(),
                )

                if uploaded_df["question_id"].duplicated().any():
                    st.warning(
                        "Duplicate question IDs detected. "
                        "Consider making them unique."
                    )

                # Preview
                st.subheader("Dataset Preview")

                st.dataframe(
                    uploaded_df.head(10),
                    use_container_width=True,
                    hide_index=True,
                )

                # Save dataset
                st.subheader("Save Dataset")

                dataset_name = st.text_input(
                    "Dataset name",
                    value=Path(uploaded_dataset.name).stem,
                )

                if st.button("Save Dataset"):

                    safe_name = re.sub(
                        r"[^A-Za-z0-9_-]+",
                        "_",
                        dataset_name.strip(),
                    ).strip("_")

                    if not safe_name:
                        st.error("Please enter a valid dataset name.")

                    else:
                        save_directory = Path(
                            "datasets/user_uploads"
                        )

                        save_directory.mkdir(
                            parents=True,
                            exist_ok=True,
                        )

                        save_path = (
                            save_directory / f"{safe_name}.csv"
                        )

                        if save_path.exists():
                            st.warning(
                                "A dataset with this name already "
                                "exists. Choose another name."
                            )

                        else:
                            uploaded_df.to_csv(
                                save_path,
                                index=False,
                            )

                            st.success(
                                f"Dataset saved successfully: "
                                f"{save_path}"
                            )

    except Exception as error:
        st.error(f"Could not read the uploaded dataset: {error}")

st.divider()



# --------------------------------------------------
# EXPERIMENT CONFIGURATION
# --------------------------------------------------

st.header("Experiment Configuration")

# Discover available datasets
dataset_directory = Path("datasets")

available_datasets = sorted(
    dataset_directory.rglob("*.csv")
) if dataset_directory.exists() else []

if not available_datasets:
    st.warning("No datasets found. Upload a dataset first.")

else:

    dataset_options = {
        str(path): (
            f"{path.stem} ({path.parent})"
        )
        for path in available_datasets
    }

    selected_dataset = st.selectbox(
        "Select dataset",
        options=list(dataset_options.keys()),
        format_func=lambda path: dataset_options[path],
    )

    # Read dataset information
    try:
        selected_df = pd.read_csv(selected_dataset)

        st.caption(
            f"{len(selected_df)} questions | "
            f"{len(selected_df.columns)} columns"
        )

        required_columns = {
            "question_id",
            "question",
            "answer",
        }

        if not required_columns.issubset(selected_df.columns):
            st.error(
                "Selected dataset must contain: "
                "question_id, question, answer."
            )

        else:

            col1, col2= st.columns(2)

            with col1:

                experiment_name = st.text_input(
                    "Experiment name",
                    value="Reasoning Budget Experiment",
                )


                st.subheader("Model Configuration")

                model_name = st.text_input(
                    "Model identifier",
                    value=os.getenv("API_MODEL", ""),
                    help="Example: provider/model-name",
                )

                api_base_url = st.text_input(
                    "API Base URL",
                    value=os.getenv("API_BASE_URL", ""),
                    help="Your OpenAI-compatible API endpoint.",
                )

                api_key = st.text_input(
                    "API Key (optional override)",
                    value="",
                    type="password",
                    help="Leave blank to use API_KEY from your .env file.",
                )


                selected_strategies = st.multiselect(
                    "Reasoning strategies",
                    options=list(STRATEGY_OPTIONS.keys()),
                    default=list(STRATEGY_OPTIONS.keys()),
                )

            with col2:

                selected_budgets = st.multiselect(
                    "Maximum output-token budgets",
                    options=[32, 64, 128, 256, 512],
                    default=[32, 128, 256],
                )

            max_questions = st.number_input(
                "Maximum questions per strategy and budget",
                min_value=1,
                max_value=len(selected_df),
                value=min(3, len(selected_df)),
                step=1,
            )

            st.info(
                f"Your experiment will execute "
                f"{len(selected_strategies)} strategies "
                f"× {len(selected_budgets)} budgets "
                f"× {max_questions} questions."
            )

            if st.button(
                "Run Experiment",
                type="primary",
                use_container_width=True,
            ):

                if not selected_strategies:
                    st.error("Select at least one strategy.")

                elif not selected_budgets:
                    st.error("Select at least one token budget.")

                else:

                    try:

                        with st.spinner(
                            "Running experiment... "
                            "This may take some time."
                        ):

                            experiment_id, saved_path, metrics = run_experiment(
                                dataset_path=selected_dataset,
                                selected_strategies=selected_strategies,
                                token_budgets=selected_budgets,
                                max_questions=int(max_questions),
                                experiment_name=experiment_name,
                                model_name=model_name or None,
                                api_base_url=api_base_url or None,
                                api_key=api_key or None,
                            )

                            st.session_state["selected_experiment_id"] = experiment_id

                        # Refresh cached dashboard data
                        st.cache_data.clear()

                        st.success(
                            f"Experiment completed successfully! ID: {experiment_id} "
                        )

                        st.rerun()

                    except Exception as error:
                        st.error(
                            f"Experiment failed: {error}"
                        )

    except Exception as error:
        st.error(f"Could not inspect dataset: {error}")


st.divider()



# --------------------------------------------------
# EXPERIMENT HISTORY
# --------------------------------------------------

st.header("Experiment History")

store = ExperimentStore()
experiments = store.list_experiments()

if experiments:

    history_df = pd.DataFrame(experiments)

    history_columns = [
        column
        for column in [
            "experiment_id",
            "experiment_name",
            "created_at",
            "status",
            "dataset_path",
            "dataset_sha256",
            "model_name",
            "actual_question_count",
            "evaluation_method",
        ]
        if column in history_df.columns
    ]

    st.dataframe(
        history_df[history_columns],
        use_container_width=True,
        hide_index=True,
    )

    completed_experiments = [
        item for item in experiments
        if item["status"] == "completed"
    ]

    if completed_experiments:


        # --------------------------------------------------
        # CROSS-EXPERIMENT COMPARISON
        # --------------------------------------------------

        st.subheader("Compare Multiple Experiments")

        comparison_options = {
            item["experiment_id"]: (
                item.get("experiment_name", "Unnamed")
                + " — "
                + item["experiment_id"][:8]
            )
            for item in completed_experiments
        }

        comparison_ids = st.multiselect(
            "Select experiments to compare",
            options=list(comparison_options.keys()),
            format_func=lambda x: comparison_options[x],
            help="Select two or more completed experiments.",
        )

        if len(comparison_ids) >= 2:

            comparison_frames = []

            for experiment_id in comparison_ids:

                experiment = next(
                    item for item in completed_experiments
                    if item["experiment_id"] == experiment_id
                )

                results_path = (
                    Path("results/experiments")
                    / experiment_id
                    / "results.csv"
                )

                if not results_path.exists():
                    st.warning(
                        f"Results missing for {experiment_id}"
                    )
                    continue

                experiment_df = load_results(results_path)

                experiment_df["experiment_id"] = experiment_id
                experiment_df["experiment_label"] = (
                    comparison_options[experiment_id]
                )
                experiment_df["model_name"] = experiment.get(
                    "model_name", "Unknown"
                )
                experiment_df["dataset_sha256"] = experiment.get(
                    "dataset_sha256", "Unknown"
                )

                comparison_frames.append(experiment_df)

            if len(comparison_frames) >= 2:

                comparison_df = pd.concat(
                    comparison_frames,
                    ignore_index=True,
                )

                # Warn if experiments use different datasets.
                dataset_versions = comparison_df[
                    "dataset_sha256"
                ].nunique()

                if dataset_versions > 1:
                    st.warning(
                        "These experiments use different datasets. "
                        "Their accuracy scores may not be directly "
                        "comparable."
                    )

                st.markdown("#### Experiment overview")

                overview = comparison_df[
                    [
                        "experiment_label",
                        "model_name",
                        "strategy_name",
                        "token_budget",
                    ]
                ].drop_duplicates()

                st.dataframe(
                    overview,
                    use_container_width=True,
                    hide_index=True,
                )

                comparison_summary = (
                    comparison_df
                    .groupby(
                        [
                            "experiment_label",
                            "model_name",
                            "strategy_name",
                            "token_budget",
                        ]
                    )
                    .agg(
                        total_questions=("question_id", "count"),
                        accuracy=("is_correct", "mean"),
                        average_tokens=("token_count", "mean"),
                        average_latency=("latency_seconds", "mean"),
                    )
                    .reset_index()
                )

                st.markdown("#### Accuracy comparison")

                accuracy_comparison = px.bar(
                    comparison_summary,
                    x="experiment_label",
                    y="accuracy",
                    color="strategy_name",
                    facet_col="token_budget",
                    barmode="group",
                    hover_data=["model_name", "total_questions"],
                    labels={
                        "experiment_label": "Experiment",
                        "accuracy": "Accuracy",
                        "strategy_name": "Strategy",
                        "token_budget": "Output-token budget",
                    },
                )

                accuracy_comparison.update_yaxes(
                    tickformat=".0%",
                    range=[0, 1.05],
                )

                st.plotly_chart(
                    accuracy_comparison,
                    use_container_width=True,
                )

                st.markdown("#### Token consumption comparison")

                token_comparison = px.bar(
                    comparison_summary,
                    x="experiment_label",
                    y="average_tokens",
                    color="strategy_name",
                    facet_col="token_budget",
                    barmode="group",
                    labels={
                        "experiment_label": "Experiment",
                        "average_tokens": "Average completion tokens",
                        "strategy_name": "Strategy",
                    },
                )

                st.plotly_chart(
                    token_comparison,
                    use_container_width=True,
                )

                st.markdown("#### Response latency comparison")

                latency_comparison = px.bar(
                    comparison_summary,
                    x="experiment_label",
                    y="average_latency",
                    color="strategy_name",
                    facet_col="token_budget",
                    barmode="group",
                    labels={
                        "experiment_label": "Experiment",
                        "average_latency": "Average latency (seconds)",
                        "strategy_name": "Strategy",
                    },
                )

                st.plotly_chart(
                    latency_comparison,
                    use_container_width=True,
                )

                st.markdown("#### Detailed comparison data")

                st.dataframe(
                    comparison_summary,
                    use_container_width=True,
                    hide_index=True,
                )

                comparison_csv = comparison_summary.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Comparison (CSV)",
                    data=comparison_csv,
                    file_name="experiment_comparison.csv",
                    mime="text/csv",
                )

        elif len(comparison_ids) == 1:
            st.info("Select at least two experiments to compare.")


        experiment_ids = [
            item["experiment_id"]
            for item in completed_experiments
        ]

        default_id = st.session_state.get(
            "selected_experiment_id",
            experiment_ids[0],
        )

        if default_id not in experiment_ids:
            default_id = experiment_ids[0]

        selected_experiment_id = st.selectbox(
            "Select experiment to analyze",
            options=experiment_ids,
            index=experiment_ids.index(default_id),
            format_func=lambda experiment_id: next(
                (
                    item["experiment_name"]
                    + " — "
                    + experiment_id
                    for item in completed_experiments
                    if item["experiment_id"] == experiment_id
                ),
                experiment_id,
            ),
        )

        st.session_state["selected_experiment_id"] = (
            selected_experiment_id
        )

        RESULTS_FILE = (
            Path("results/experiments")
            / selected_experiment_id
            / "results.csv"
        )

        st.write("Selected experiment:", selected_experiment_id)
        st.write("Expected results path:", RESULTS_FILE.resolve())
        st.write("File exists:", RESULTS_FILE.exists())

    else:
        st.info("No completed experiments available yet.")
        st.stop()

else:
    # Preserve access to results generated by the older version.
    legacy_results = Path(
        "results/grok_budget_comparison.csv"
    )

    if legacy_results.exists():
        st.info(
            "No registered experiments yet. "
            "Displaying legacy experiment results."
        )
        RESULTS_FILE = legacy_results

    else:
        st.info(
            "Run your first experiment to see results here."
        )
        st.stop()


# --------------------------------------------------
# LOAD SELECTED EXPERIMENT RESULTS
# --------------------------------------------------

try:
    df = load_results(RESULTS_FILE)

except Exception as error:
    st.error(f"Could not load results: {error}")
    st.stop()

if df.empty:
    st.warning("The selected experiment contains no valid records.")
    st.stop()


# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.header("Experiment Filters")

available_strategies = sorted(df["strategy_name"].unique())

selected_strategies = st.sidebar.multiselect(
    "Select reasoning strategies",
    options=available_strategies,
    default=available_strategies,
)

available_budgets = sorted(df["token_budget"].unique())

selected_budgets = st.sidebar.multiselect(
    "Select token budgets",
    options=available_budgets,
    default=available_budgets,
)

filtered_df = df[
    df["strategy_name"].isin(selected_strategies)
    & df["token_budget"].isin(selected_budgets)
]

if filtered_df.empty:
    st.warning("No results match the selected filters.")
    st.stop()


# --------------------------------------------------
# SUMMARY METRICS
# --------------------------------------------------

total_responses = len(filtered_df)

overall_accuracy = filtered_df["is_correct"].mean()

average_tokens = filtered_df["token_count"].mean()

average_latency = filtered_df["latency_seconds"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Responses", total_responses)

col2.metric("Overall Accuracy", f"{overall_accuracy:.1%}")

col3.metric("Average Tokens", f"{average_tokens:.2f}")

col4.metric("Average Latency", f"{average_latency:.3f} s")


st.divider()


# --------------------------------------------------
# GROUP RESULTS
# --------------------------------------------------

summary = (
    filtered_df
    .groupby(["strategy_name", "token_budget"])
    .agg(
        total_questions=("question_id", "count"),
        correct_answers=("is_correct", "sum"),
        evaluated_questions=("is_complete", "sum"),
        incomplete_responses=(
            "is_complete",
            lambda values: (~values).sum()
        ),
        average_tokens=("token_count", "mean"),
        average_latency=("latency_seconds", "mean"),
    )
    .reset_index()
)

summary["accuracy"] = (
    summary["correct_answers"]
    / summary["evaluated_questions"].replace(0, float("nan"))
).fillna(0)


# --------------------------------------------------
# ACCURACY CHART
# --------------------------------------------------

st.subheader("1. Accuracy vs Token Budget")

accuracy_chart = px.line(
    summary,
    x="token_budget",
    y="accuracy",
    color="strategy_name",
    markers=True,
    hover_data=[
        "total_questions",
        "correct_answers",
    ],
    labels={
        "token_budget": "Maximum Output Tokens",
        "accuracy": "Accuracy",
        "strategy_name": "Strategy",
    },
)

accuracy_chart.update_yaxes(
    tickformat=".0%",
    range=[0, 1.05],
)

st.plotly_chart(accuracy_chart, use_container_width=True)


# --------------------------------------------------
# TOKEN USAGE CHART
# --------------------------------------------------

st.subheader("2. Average Token Consumption")

token_chart = px.line(
    summary,
    x="token_budget",
    y="average_tokens",
    color="strategy_name",
    markers=True,
    labels={
        "token_budget": "Maximum Output Tokens",
        "average_tokens": "Average Completion Tokens",
        "strategy_name": "Strategy",
    },
)

st.plotly_chart(token_chart, use_container_width=True)


# --------------------------------------------------
# LATENCY CHART
# --------------------------------------------------

st.subheader("3. Average Response Latency")

latency_chart = px.line(
    summary,
    x="token_budget",
    y="average_latency",
    color="strategy_name",
    markers=True,
    labels={
        "token_budget": "Maximum Output Tokens",
        "average_latency": "Average Latency (seconds)",
        "strategy_name": "Strategy",
    },
)

st.plotly_chart(latency_chart, use_container_width=True)


# --------------------------------------------------
# FINISH REASON ANALYSIS
# --------------------------------------------------

if "finish_reason" in filtered_df.columns:

    st.subheader("4. Response Completion Analysis")

    finish_summary = (
        filtered_df
        .groupby(["strategy_name", "token_budget", "finish_reason"])
        .size()
        .reset_index(name="response_count")
    )

    finish_chart = px.bar(
        finish_summary,
        x="token_budget",
        y="response_count",
        color="finish_reason",
        facet_col="strategy_name",
        barmode="stack",
        labels={
            "token_budget": "Maximum Output Tokens",
            "response_count": "Number of Responses",
            "finish_reason": "Finish Reason",
            "strategy_name": "Strategy",
        },
    )

    st.plotly_chart(finish_chart, use_container_width=True)


# --------------------------------------------------
# DETAILED RESULTS
# --------------------------------------------------

st.divider()

st.subheader("5. Detailed Experiment Results")

display_columns = [
    column
    for column in [
        "question_id",
        "strategy_name",
        "token_budget",
        "token_count",
        "is_correct",
        "latency_seconds",
        "finish_reason",
        "evaluation_status",
        "is_complete",
        "extracted_answer",
    ]
    if column in filtered_df.columns
]

st.dataframe(
    filtered_df[display_columns],
    use_container_width=True,
    hide_index=True,
)


# --------------------------------------------------
# SUMMARY TABLE
# --------------------------------------------------

st.subheader("6. Strategy Comparison")

st.dataframe(
    summary,
    use_container_width=True,
    hide_index=True,
)


# --------------------------------------------------
# EXPORT FILTERED RESULTS
# --------------------------------------------------

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Results (CSV)",
    data=csv_data,
    file_name="reasoning_budget_results.csv",
    mime="text/csv",
)

st.caption(
    "Reasoning Budget Lab | Experimental results are preliminary. "
    "Accuracy depends on the dataset and evaluation method."
)
