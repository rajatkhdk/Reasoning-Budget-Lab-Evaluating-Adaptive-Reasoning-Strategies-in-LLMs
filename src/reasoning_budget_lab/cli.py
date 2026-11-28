import argparse

def main():
    parser = argparse.ArgumentParser(
        prog="rbl",
        description="Reasoning Budget Lab - LLM reasoning experiments"
    )

    parser.add_argument(
        "--version",
        action="version",
        version="Reasoning Budget Lab v0.1.0"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        help="Available commands"
    )

    # Project status command
    subparsers.add_parser(
        "info",
        help="Show project information and status"
    )

    args = parser.parse_args()

    if args.command == "info":
        print("Reasoning Budget Lab - LLM reasoning experiments")
        print("--------------------")
        print("Version: 0.1.0")
        print("Status: Active development")
        print("Purpose: Study efficient LLM reasoning")
        print("Focus: Reasoning quality vs computational budget\n")

    elif args.command is None:
        parser.print_help()


if __name__ == "__main__":
    main()