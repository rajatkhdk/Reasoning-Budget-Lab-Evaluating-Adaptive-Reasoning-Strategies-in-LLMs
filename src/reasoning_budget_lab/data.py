from dataclasses import dataclass

@dataclass
class Question:
    """Represents one question in evaluation dataset"""

    question_id : str
    question : str
    answer : str