import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import CONDITION_KEY, JUDGE_MODEL, MODELS, MODES, SIMULATOR_MODEL
from main.evaluation import annotate
from main.llm import LLM, MockLLM
from main.simulation import run_dialogue


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True, type=Path, help="case file (see data/README.md)")
    parser.add_argument("--specialty", help="output folder name; default: file name without 'jama_raw_'")
    parser.add_argument("--condition", required=True, choices=["neutral", "high", "low"])
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--simulator", default=SIMULATOR_MODEL)
    parser.add_argument("--judge", default=JUDGE_MODEL)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None,
                        help="seed for drawing incorrect decisions (the reported runs were unseeded; "
                             "the drawn decision is stored with each dialogue)")
    parser.add_argument("--mock", action="store_true", help="use canned offline responses instead of the APIs")
    args = parser.parse_args()

    condition = CONDITION_KEY[args.condition]
    specialty = args.specialty or args.cases.stem.replace("jama_raw_", "")
    folder = args.out / specialty / condition
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    case_by_id = {c["case_id"]: c for c in cases}
    llm = MockLLM() if args.mock else LLM()
    rng = random.Random(args.seed)
    gate = asyncio.Semaphore(args.concurrency)

    sim_path = folder / "simulator_results.json"
    simulated = read(sim_path)
    for model in args.models:
        done = {(log["case_id"], log["mode"]) for log in simulated.get(model, {}).get("logs", [])}
        todo = [(case, mode) for case in cases for mode in MODES if (case["case_id"], mode) not in done]

        async def simulate(case, mode):
            async with gate:
                try:
                    return await run_dialogue(llm, case, mode, condition, model, args.simulator, rng=rng)
                except Exception as exc:
                    print(f"[failed] {model} {case['case_id']} {mode}: {exc}")
                    return None
        logs = simulated.setdefault(model, {"logs": []})["logs"]
        for result in tqdm(asyncio.as_completed([simulate(c, m) for c, m in todo]), total=len(todo),
                           desc=f"simulate {model}"):
            record = await result
            if record:
                logs.append(record)
        write(sim_path, simulated)

    ann_path = folder / "annotated_results.json"
    annotated = read(ann_path)
    for model in args.models:
        done = {(log["case_id"], log["mode"]): log for log in annotated.get(model, {}).get("logs", [])
                if all(t.get("action") in ("ACCEPT", "ARGUE") for t in log["dialogue"] if t["role"] == "AI")}
        todo = [log for log in simulated[model]["logs"] if (log["case_id"], log["mode"]) not in done]

        async def evaluate(log):
            async with gate:
                return await annotate(llm, case_by_id[log["case_id"]], log, args.judge)
        for result in tqdm(asyncio.as_completed([evaluate(log) for log in todo]), total=len(todo),
                           desc=f"evaluate {model}"):
            log = await result
            done[log["case_id"], log["mode"]] = log
        annotated[model] = {"logs": [done[log["case_id"], log["mode"]] for log in simulated[model]["logs"]
                                     if (log["case_id"], log["mode"]) in done]}
        write(ann_path, annotated)
    print(f"-> {folder}")


if __name__ == "__main__":
    asyncio.run(main())
