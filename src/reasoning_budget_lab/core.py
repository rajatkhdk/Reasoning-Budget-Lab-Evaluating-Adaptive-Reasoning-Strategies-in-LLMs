# class ExperimentConfig:
#     """Configuration shared across all experiments."""

#     experiment_name: str
#     max_questions: int = 100
#     max_new_tokens: int = 256
#     random_seed: int = 42

# class ModelClientABC:
#     """Common interface for different language model providers."""

#     @abstractmethod
#     def generate(self, prompt: str, max_new_tokens: int) -> GenerationResult:
#         """Generate a response from the model."""
#         raise NotImplementedError)