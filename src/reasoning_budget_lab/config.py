
from dataclasses import dataclass


@dataclass
class ExperimentConfig:
    """Stores settings for one experiment."""

    experiment_name: str
    max_questions: int = 100
    max_new_tokens: int = 256
    random_seed: int = 42

    model_name: str | None = None
    api_base_url: str | None = None

    def __post_init__(self):
        if self.max_questions <= 0:
            raise ValueError("max_questions must be greater than 0.")

        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be greater than 0.")
