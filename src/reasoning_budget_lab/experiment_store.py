import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class ExperimentStore:
    """Manages persistent experiment records"""

    def __init__(self, root: str | Path = "results/experiments"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

        self.registry_path = Path(
            "results/experiment_registry.json"
        )

        self.registry_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not self.registry_path.exists():
            self._write_registry([])

    def _read_registry(self):
        with self.registry_path.open(
            "r", encoding="utf-8"
        ) as file:
            return json.load(file)

    def _write_registry(self, records):
        temporary_path = self.registry_path.with_suffix(".tmp")

        with temporary_path.open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(records, file, indent=4)

        temporary_path.replace(self.registry_path)

    def create_experiment(self, config: dict):
        """Create a unique experiment and save its configuration."""

        timestamp = datetime.now(timezone.utc)

        experiment_id = (
            f"exp_{timestamp.strftime('%Y%m%d_%H%M%S')}_"
            f"{uuid4().hex[:6]}"
        )

        experiment_path = self.root / experiment_id
        experiment_path.mkdir(parents=True, exist_ok=False)

        metadata = {
            "experiment_id": experiment_id,
            "created_at": timestamp.isoformat(),
            "status": "running",
            **config,
        }

        config_path = experiment_path / "config.json"

        with config_path.open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(metadata, file, indent=4)

        registry = self._read_registry()
        registry.append(metadata)
        self._write_registry(registry)

        return experiment_id, experiment_path

    def update_experiment(self, experiment_id: str, updates: dict):
        """Update experiment metadata and registry."""

        registry = self._read_registry()

        matching_record = next(
            (
                record
                for record in registry
                if record["experiment_id"] == experiment_id
            ),
            None,
        )

        if matching_record is None:
            raise ValueError(
                f"Experiment not found: {experiment_id}"
            )

        matching_record.update(updates)

        experiment_path = self.root / experiment_id
        config_path = experiment_path / "config.json"

        with config_path.open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(matching_record, file, indent=4)

        self._write_registry(registry)

    def complete_experiment(
        self,
        experiment_id: str,
        summary: dict,
    ):
        """Save summary metrics and mark experiment completed."""

        experiment_path = self.root / experiment_id

        summary_path = experiment_path / "summary.json"

        with summary_path.open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(summary, file, indent=4)

        self.update_experiment(
            experiment_id,
            {
                "status": "completed",
                "completed_at": datetime.now(
                    timezone.utc
                ).isoformat(),
            },
        )

    def fail_experiment(
        self,
        experiment_id: str,
        error: str,
    ):
        """Record experiment failure."""

        self.update_experiment(
            experiment_id,
            {
                "status": "failed",
                "error": error,
                "completed_at": datetime.now(
                    timezone.utc
                ).isoformat(),
            },
        )

    def list_experiments(self):
        """Return all registered experiments, newest first."""

        records = self._read_registry()

        return sorted(
            records,
            key=lambda item: item["created_at"],
            reverse=True,
        )