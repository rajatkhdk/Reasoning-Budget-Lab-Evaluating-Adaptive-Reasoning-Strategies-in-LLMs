from reasoning_budget_lab.dataset import DatasetLoader

def main():
    # 1. Load dataset
    loader = DatasetLoader()

    questions = loader.load_csv(
        "datasets/sample_questions.csv"
    )

    print("Questions loaded:", len(questions))

if __name__ == "__main__":
    main()