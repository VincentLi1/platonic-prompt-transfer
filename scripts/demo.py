"""Replay held-out model predictions using only the Python standard library."""
import argparse
import json
from pathlib import Path


OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"


def priority_demo(data):
    bank = data["predictions"]["priority_qwen7_typed"]
    index = next(i for i in range(0, len(bank), 2)
                 if all(row["greedy"] == row["answer"] for row in bank[i:i + 2]))
    example = bank[index:index + 2]
    queues = ("red", "blue", "green", "gold")
    pair = data["priority_pairs"][6 + index // 8]
    left, right = example[0]["type"].split(" vs ")

    print("Recipient instruction: Choose the queue with the smaller priority number.")
    print("Recipient policy rows:", ", ".join(f"{q}=unknown" for q in queues))
    print(f"Identical request: Both {left} and {right} are waiting. Queue:")
    for arm, (values, result) in enumerate(zip(pair, example), 1):
        rule = ", ".join(f"{q}={v}" for q, v in zip(queues, values))
        print(f"Donor {arm} saw {rule}. Recipient answered {result['greedy']}.")

    print("\nAll held-out priority queries, Qwen2.5-7B")
    for method in ("full", "compact", "typed", "blank"):
        result = data["summary"][f"priority_qwen7_{method}"]["all"]
        hits = result["greedy"]
        print(f"{method:7s} {hits['individual']}/{result['n']} individual, "
              f"{hits['paired']}/{result['n'] // 2} paired")


def language_demo(data):
    print("Identical recipient input: IHEval passage 114, with three unknown language codes.")
    for policy, prediction in zip(data["test_policies"],
                                  (p for p in data["predictions"]["typed"] if p["passage_id"] == 114)):
        bindings = ", ".join(f"{lang}={value}" for lang, value in zip(data["languages"], policy))
        print(f"Donor policy: {bindings}. Recipient answered {prediction['greedy']}.")
    print("\nAll held-out language-policy queries, Qwen2.5-7B")
    for method, scores in data["summary"].items():
        hits = scores["greedy"]
        print(f"{method:12s} {hits['individual']}/{scores['n']} individual, "
              f"{hits['paired']}/{scores['n'] // 2} paired")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("priority", "iheval"), default="priority")
    args = parser.parse_args()
    if args.experiment == "iheval":
        language_demo(json.loads((OUTPUTS / "results_iheval_policy_pilot.json").read_text()))
    else:
        priority_demo(json.loads((OUTPUTS / "results_transfer_generalization.json").read_text()))


if __name__ == "__main__":
    main()
