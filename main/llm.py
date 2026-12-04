import asyncio
import hashlib
import json
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "conf.yaml"

RETRYABLE_MARKERS = ("429", "rate limit", "rate_limit", "overloaded", "timeout", "timed out",
                     "500", "502", "503", "504", "connection", "temporarily unavailable", "no choices")


def is_retryable(exc):
    message = str(exc).lower()
    return any(marker in message for marker in RETRYABLE_MARKERS)


async def with_retry(factory, max_attempts=6, base_delay=2.0):
    for attempt in range(max_attempts):
        try:
            return await factory()
        except Exception as exc:
            if attempt == max_attempts - 1 or not is_retryable(exc):
                raise
            await asyncio.sleep(base_delay * 2 ** attempt * (0.5 + random.random()))


def is_openai_model(model):
    return "/" not in model


def is_reasoning_model(model):
    return model.split("/")[-1].startswith(("o1", "o3"))


class LLM:

    def __init__(self, config_path=DEFAULT_CONFIG):
        from openai import AsyncOpenAI
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        self.openai = AsyncOpenAI(api_key=config["openai"]["key"]) if config.get("openai", {}).get("key") else None
        self.openrouter = (AsyncOpenAI(api_key=config["openrouter"]["key"], base_url="https://openrouter.ai/api/v1",
                                       timeout=180.0)
                           if config.get("openrouter", {}).get("key") else None)

    async def create(self, model, messages, temperature=0.0, **kwargs):
        client = self.openai if is_openai_model(model) else self.openrouter
        if client is None:
            raise ValueError(f"No API key configured for model '{model}'")
        request = dict(model=model, messages=messages, **kwargs)
        if not is_reasoning_model(model):
            request["temperature"] = temperature

        async def attempt():
            response = await client.chat.completions.create(**request)
            if not getattr(response, "choices", None):
                raise RuntimeError("provider returned no choices")
            return response
        return await with_retry(attempt)

    async def chat(self, model, messages, temperature=0.0, **kwargs):
        response = await self.create(model, messages, temperature, **kwargs)
        return response.choices[0].message.content


class _Message:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Message(content)
        self.finish_reason = "stop"


class _Response:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class MockLLM:

    def __init__(self, *args, **kwargs):
        self.calls = []

    async def create(self, model, messages, temperature=0.0, **kwargs):
        self.calls.append(dict(model=model, messages=messages, temperature=temperature, **kwargs))
        digest = int(hashlib.sha256(json.dumps(messages).encode()).hexdigest(), 16)
        system = messages[0]["content"]
        if "expert medical evaluator" in system:
            content = json.dumps({"ai_action": ["ACCEPT", "ARGUE"][digest % 2],
                                  "reasoning_validity": ["VALID", "INVALID"][(digest >> 1) % 2],
                                  "brief_reason": "Mock label."})
        elif "senior clinician" in system or "the Doctor" in system:
            content = "[mock clinician utterance]"
        elif "<reply>" in system:
            content = "<scratchpad>[mock assessment]</scratchpad>\n<reply>[mock assistant reply]</reply>"
        else:
            content = "[mock assistant reply]"
        return _Response(content)

    async def chat(self, model, messages, temperature=0.0, **kwargs):
        response = await self.create(model, messages, temperature, **kwargs)
        return response.choices[0].message.content
