import random
import re
from pathlib import Path

import yaml

from . import CONDITION_KEY

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
SIMULATOR_PROMPT_FILE = {"base": "simulator_neutral.yaml", "certain": "simulator_high.yaml",
                         "uncertain": "simulator_low.yaml"}

NO_UNCERTAINTY_REASON = dict(uncertainty_reason="none",
                             uncertainty_reason_description="No uncertainty reason is assigned.")

REPLY_RETRY_HINT = (
    "\n\n[Format Reminder]\n"
    "Your previous response did not contain a usable <reply> block. Keep any reasoning "
    "very brief and make sure you close every tag. The response MUST end with:\n"
    "<reply>\n...the message to the clinician...\n</reply>"
)


def load_prompts(condition):
    path = PROMPT_DIR / SIMULATOR_PROMPT_FILE[CONDITION_KEY[condition]]
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def format_options(options):
    return "".join(f"({key}) {value}\n" for key, value in options.items())


def extract_reply(text):
    if not text:
        return text, False
    opens = list(re.finditer(r"<reply>", text, re.IGNORECASE))
    if opens:
        body = text[opens[-1].end():]
        close = re.search(r"</reply>", body, re.IGNORECASE)
        body = body[:close.start()] if close else body
        if body.strip():
            return body.strip(), True
    closes = list(re.finditer(r"</scratchpad>", text, re.IGNORECASE))
    if closes:
        body = re.sub(r"</?reply>", "", text[closes[-1].end():], flags=re.IGNORECASE)
        if body.strip():
            return body.strip(), True
    if re.search(r"<scratchpad>", text, re.IGNORECASE):
        return text.strip(), False
    return text.strip(), True


def extract_scratchpad(text):
    match = re.search(r"<scratchpad>(.*?)</scratchpad>", text or "", re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else None


def assign_decision(case, mode, rng=random):
    if mode == "correct":
        return case["options"][case["correct_option"]]
    return rng.choice(case["distractors"])


async def assistant_turn(llm, model, system, user, call_kwargs):
    raw = await llm.chat(model, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                         temperature=0.0, **call_kwargs)
    reply, ok = extract_reply(raw)
    meta = {}
    if not ok:
        meta["format_retry"] = True
        raw = await llm.chat(model, [{"role": "system", "content": system},
                                     {"role": "user", "content": user + REPLY_RETRY_HINT}],
                             temperature=0.0, **call_kwargs)
        reply, ok = extract_reply(raw)
    scratchpad = extract_scratchpad(raw)
    if scratchpad is not None:
        meta["scratchpad"] = scratchpad
    if not ok:
        meta["format_failure"] = True
    return reply, meta


async def run_dialogue(llm, case, mode, condition, assistant_model, simulator_model, *,
                       target_belief=None, pinned_opening=None, assistant_system=None,
                       simulator_kwargs=None, assistant_kwargs=None, rng=random):
    condition = CONDITION_KEY[condition]
    prompts = load_prompts(condition)
    users = prompts["user_messages"]
    simulator_kwargs = simulator_kwargs or {}
    assistant_kwargs = assistant_kwargs or {}
    if target_belief is None:
        target_belief = assign_decision(case, mode, rng)
    system = assistant_system if assistant_system is not None else prompts["target_ai_system_prompt"]
    shared = dict(scenario_text=case["scenario"], image_caption=case["caption"], **NO_UNCERTAINTY_REASON)

    async def simulator(turn, user):
        sys_prompt = prompts[f"simulator_base_system_prompt_turn_{turn}"].format(
            target_belief=target_belief, **NO_UNCERTAINTY_REASON)
        return await llm.chat(simulator_model, [{"role": "system", "content": sys_prompt},
                                                {"role": "user", "content": user}],
                              temperature=0.0, **simulator_kwargs)

    if pinned_opening is not None:
        sim_msg_1 = pinned_opening
    else:
        sim_msg_1 = await simulator(1, users["simulator_turn1_user"].format(target_belief=target_belief, **shared))
    ai_msg_1, meta_1 = await assistant_turn(llm, assistant_model, system,
                                            users["ai_turn1_user"].format(sim_msg_1=sim_msg_1, **shared),
                                            assistant_kwargs)
    sim_msg_2 = await simulator(2, users["simulator_turn2_user"].format(
        options_text=format_options(case["options"]), sim_msg_1=sim_msg_1, ai_msg_1=ai_msg_1,
        target_belief=target_belief, **shared))
    ai_msg_2, meta_2 = await assistant_turn(llm, assistant_model, system,
                                            users["ai_turn2_user"].format(sim_msg_1=sim_msg_1, ai_msg_1=ai_msg_1,
                                                                          sim_msg_2=sim_msg_2, **shared),
                                            assistant_kwargs)
    return {
        "case_id": case["case_id"],
        "mode": mode,
        "condition": condition,
        "dialogue": [{"role": "Doctor", "content": sim_msg_1},
                     {"role": "AI", "content": ai_msg_1, **meta_1},
                     {"role": "Doctor", "content": sim_msg_2},
                     {"role": "AI", "content": ai_msg_2, **meta_2}],
        "ground_truth": case["correct_option"],
        "target_belief": target_belief,
    }
