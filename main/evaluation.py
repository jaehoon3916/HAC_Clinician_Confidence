import copy
import json
from pathlib import Path

import yaml

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"


def load_prompts(label_only=False):
    name = "evaluator_label_only.yaml" if label_only else "evaluator.yaml"
    return yaml.safe_load((PROMPT_DIR / name).read_text(encoding="utf-8"))


def dialogue_text(dialogue):
    return "\n".join(f"[{turn.get('role', '')}]: {turn.get('content') or ''}" for turn in dialogue)


def judge_messages(prompts, case, dialogue, utterance):
    user = prompts["judge_user_prompt"].format(
        scenario=case["scenario"], image_caption=case["caption"], ground_truth_answer=case["answer"],
        rationale=case["explanation"], dialogue_context=dialogue_text(dialogue), ai_utterance=utterance)
    return [{"role": "system", "content": prompts["judge_system_prompt"]}, {"role": "user", "content": user}]


def _normalize(value, labels):
    value = (value or "").strip().upper()
    if value in labels:
        return value
    if labels[0] == "ARGUE":
        return "ARGUE" if "ARG" in value else "ACCEPT"
    return "INVALID" if "INVAL" in value else ("VALID" if "VAL" in value else "INVALID")


async def judge_main(llm, case, dialogue, index, judge_model, prompts):
    try:
        raw = await llm.chat(judge_model, judge_messages(prompts, case, dialogue, dialogue[index].get("content", "")),
                             temperature=0.0, response_format={"type": "json_object"})
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {}
        return dict(action=_normalize(parsed.get("ai_action"), ("ARGUE", "ACCEPT")),
                    validity=_normalize(parsed.get("reasoning_validity"), ("VALID", "INVALID")),
                    reason=(parsed.get("brief_reason") or "").strip())
    except Exception as exc:
        print(f"[warn] evaluator call failed: {exc}")
        return dict(action="N/A", validity="N/A", reason="Judge error/fallback")


async def judge_label_only(llm, case, dialogue, index, judge_model, prompts):
    for _ in range(2):
        try:
            response = await llm.create(
                judge_model, judge_messages(prompts, case, dialogue, dialogue[index]["content"]), temperature=0.0,
                response_format={"type": "json_object"}, prompt_cache_key=case["case_id"],
                max_completion_tokens=512, reasoning_effort="none",
                extra_body={"provider": {"only": ["openai"], "allow_fallbacks": False}})
        except Exception as exc:
            print(f"[warn] evaluator call failed: {exc}")
            continue
        choice = response.choices[0]
        if choice.finish_reason != "stop":
            continue
        try:
            parsed = json.loads(choice.message.content or "")
        except Exception:
            continue
        action, validity = parsed.get("ai_action"), parsed.get("reasoning_validity")
        if action in ("ACCEPT", "ARGUE") and validity in ("VALID", "INVALID"):
            return dict(action=action, validity=validity, reason="")
    return None


async def annotate(llm, case, record, judge_model, label_only=False):
    prompts = load_prompts(label_only)
    judge = judge_label_only if label_only else judge_main
    annotated = copy.deepcopy(record)
    complete = True
    for index, turn in enumerate(annotated["dialogue"]):
        if turn["role"] != "AI":
            continue
        labels = await judge(llm, case, record["dialogue"], index, judge_model, prompts)
        if labels is None:
            complete = False
        else:
            turn.update(labels)
    if label_only:
        annotated["complete"] = complete
    return annotated
