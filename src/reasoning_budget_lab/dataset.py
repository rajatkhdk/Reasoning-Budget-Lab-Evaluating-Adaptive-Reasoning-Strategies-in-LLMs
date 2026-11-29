
import csv
from pathlib import Path

from reasoning_budget_lab.data import Question


class DatasetLoader:
    """Loads question datasets from CSV files."""

    REQUIRED_COLUMNS = {
        "question_id",
        "question",
        "answer",
    }

    def load_csv(
        self,
        file_path: str | Path,
    ) -> list[Question]:
        """Load questions from a CSV file."""

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )

        questions = []

        with file_path.open(
            mode="r",
            encoding="utf-8",
            newline="",
        ) as file:

            reader = csv.DictReader(file)

            if not reader.fieldnames:
                raise ValueError("CSV file is empty or has no header.")

            missing_columns = (
                self.REQUIRED_COLUMNS - set(reader.fieldnames)
            )

            if missing_columns:
                raise ValueError(
                    f"Missing CSV columns: {missing_columns}"
                )

            for row_number, row in enumerate(reader, start=2):
                question_id = (row["question_id"] or "").strip()
                question_text = (row["question"] or "").strip()
                answer = (row["answer"] or "").strip()

                if not question_id or not question_text or not answer:
                    raise ValueError(
                        f"Missing data in CSV row {row_number}"
                    )

                questions.append(
                    Question(
                        question_id=question_id,
                        question=question_text,
                        answer=answer,
                    )
                )

        return questions
