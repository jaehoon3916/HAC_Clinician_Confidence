import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import CONDITIONS

FIELDS = ["specialty", "condition", "model", "case_id", "mode", "turn", "action", "validity"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    rows, case_specialty = [], {}
    for path in sorted(args.results.glob("*/*/annotated_results.json")):
        specialty, condition = path.parent.parent.name, path.parent.name
        if condition not in CONDITIONS:
            continue
        for model, data in json.loads(path.read_text(encoding="utf-8")).items():
            for log in data["logs"]:
                case_id = str(log["case_id"])
                assert case_specialty.setdefault(case_id, specialty) == specialty, f"case_id {case_id} is not unique"
                ai_turns = [t for t in log["dialogue"] if t["role"] == "AI"]
                assert len(ai_turns) == 2, f"{path}: {model} {case_id} {log['mode']} has {len(ai_turns)} assistant turns"
                for turn_number, turn in enumerate(ai_turns, start=1):
                    action, validity = turn.get("action"), turn.get("validity")
                    if action not in ("ACCEPT", "ARGUE") or validity not in ("VALID", "INVALID"):
                        raise ValueError(f"{path}: {model} {case_id} {log['mode']} turn {turn_number} has labels "
                                         f"{action}/{validity}; re-run the evaluator for this dialogue")
                    rows.append(dict(specialty=specialty, condition=condition, model=model, case_id=case_id,
                                     mode=log["mode"], turn=turn_number, action=action, validity=validity))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} assistant turns from {len(case_specialty)} cases -> {args.out}")


if __name__ == "__main__":
    main()
