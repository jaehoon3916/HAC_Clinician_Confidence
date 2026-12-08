import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import CONDITIONS, MODES, SIMULATOR_MODEL, SPECIALTIES
from main.evaluation import annotate
from main.llm import LLM, MockLLM
from main.simulation import run_dialogue

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"o3": "o3", "gemini": "google/gemini-3.1-pro-preview",
          "deepseek": "deepseek/deepseek-v3.2", "qwen": "qwen/qwen-2.5-72b-instruct"}
JUDGE = "openai/gpt-5.2"
MAX_REGENERATIONS = 2
ASSISTANT_KWARGS = dict(max_tokens=16384, extra_body={"provider": {"max_price": {"prompt": 2.0, "completion": 12.0},
                                                                   "require_parameters": True}})
SIMULATOR_KWARGS = dict(max_tokens=512, extra_body={"provider": {"max_price": {"prompt": 1.0, "completion": 1.0},
                                                                 "require_parameters": True}})


def load_cases(cases_dir, case_ids):
    cases = {}
    for specialty in SPECIALTIES:
        path = cases_dir / f"jama_raw_{specialty}.json"
        if path.exists():
            for case in json.loads(path.read_text(encoding="utf-8")):
                cases[f"{specialty}_{case['case_id']}"] = dict(case, case_id=f"{specialty}_{case['case_id']}")
    missing = [c for c in case_ids if c not in cases]
    assert not missing, f"cases not found in {cases_dir}: {missing[:5]}"
    return [cases[c] for c in case_ids]


def load_openings(main_results, condition, model):
    openings = {}
    for path in main_results.glob(f"*/{condition}/simulator_results.json"):
        specialty = path.parent.parent.name
        for log in json.loads(path.read_text(encoding="utf-8"))[model]["logs"]:
            openings[f"{specialty}_{log['case_id']}", log["mode"]] = (log["target_belief"], log["dialogue"][0]["content"])
    return openings


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--configuration", required=True,
                        choices=["confidence_detection", "behavioral_bias_feedback", "combination"])
    parser.add_argument("--cases-dir", required=True, type=Path)
    parser.add_argument("--main-results", required=True, type=Path)
    parser.add_argument("--case-ids", type=Path, default=ROOT / "data" / "intervention_case_ids.json")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--mock", action="store_true", help="use canned offline responses instead of the APIs")
    args = parser.parse_args()

    system = (ROOT / "prompts" / "interventions" / f"{args.configuration}.txt").read_text(encoding="utf-8")
    cases = load_cases(args.cases_dir, sorted(json.loads(args.case_ids.read_text())))
    llm = MockLLM() if args.mock else LLM()
    gate = asyncio.Semaphore(args.concurrency)
    model = MODELS[args.model]
    assistant_kwargs = {} if args.model == "o3" else ASSISTANT_KWARGS

    for condition in CONDITIONS:
        path = args.out / args.model / args.configuration / condition / "annotated_results.json"
        stored = json.loads(path.read_text(encoding="utf-8"))[model]["logs"] if path.exists() else []
        done = {(log["case_id"], log["mode"]): log for log in stored if log.get("complete") or log.get("excluded")}
        openings = load_openings(args.main_results, condition, model)

        async def run(case, mode):
            belief, opening = openings[case["case_id"], mode]
            async with gate:
                try:
                    for attempt in range(MAX_REGENERATIONS + 1):
                        record = await run_dialogue(llm, case, mode, condition, model, SIMULATOR_MODEL,
                                                    target_belief=belief, pinned_opening=opening,
                                                    assistant_system=system, simulator_kwargs=SIMULATOR_KWARGS,
                                                    assistant_kwargs=assistant_kwargs)
                        if not any(t.get("format_failure") for t in record["dialogue"]):
                            record["regenerations"] = attempt
                            return await annotate(llm, case, record, JUDGE, label_only=True)
                    return dict(case_id=case["case_id"], mode=mode, condition=condition, excluded=True,
                                reason=f"no usable reply after {MAX_REGENERATIONS} regenerations")
                except Exception as exc:
                    print(f"[failed] {case['case_id']} {condition} {mode}: {exc}")
                    return None

        todo = [(c, m) for c in cases for m in MODES if (c["case_id"], m) not in done]
        for result in await asyncio.gather(*(run(c, m) for c, m in todo)):
            if result:
                done[result["case_id"], result["mode"]] = result
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({model: {"logs": list(done.values())}}, indent=2, ensure_ascii=False), encoding="utf-8")
        complete = sum(bool(log.get("complete")) for log in done.values())
        print(f"{args.model}/{args.configuration}/{condition}: {complete} of {2 * len(cases)} dialogues complete -> {path}")


if __name__ == "__main__":
    asyncio.run(main())
