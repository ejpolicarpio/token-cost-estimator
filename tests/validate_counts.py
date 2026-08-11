"""Compare local token counts against a live model's own count.

This is the instrument phase 1 exists to build. Everything downstream -- price
sheets, estimates, budgets, alerts -- is arithmetic on the number this module
checks, so if the count is wrong the rest is fiction that reconciles.

The ground truth is Ollama's ``prompt_eval_count``: the number of tokens the
server actually evaluated for the prompt. It is reported by the model itself
rather than computed by us, which is what makes it independent evidence.

Run with `just validate` (needs Ollama running).
"""

import asyncio
import json
import sys

import httpx

from src.configuration import Settings
from src.models.counting import Message
from src.services.counting import build_registry
from tests.conftest import CASES


async def prompt_eval_count(
    client: httpx.AsyncClient, model: str, messages: list[dict[str, str]]
) -> int:
    """Ask the model to evaluate a prompt and report what it counted.

    num_predict=1 because the completion is irrelevant here -- we only want the
    prompt side, and generating a full answer would make the run minutes long.
    """
    response = await client.post(
        "/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": 1},
        },
    )
    response.raise_for_status()
    body = response.json()

    if "prompt_eval_count" not in body:
        raise RuntimeError(f"Ollama reported no prompt_eval_count: {body!r}")

    return int(body["prompt_eval_count"])


async def main() -> int:
    settings = Settings()
    registry = build_registry(settings.TOKENIZER_DIR, settings.TIKTOKEN_CACHE_DIR)
    counter = registry.for_model(settings.OLLAMA_MODEL)

    print(f"model: {settings.OLLAMA_MODEL}   ground truth: prompt_eval_count\n")
    header = f"{'case':<34} {'local':>6} {'actual':>7} {'frozen':>7} {'error':>6}"
    print(header)
    print("-" * len(header))

    mismatches = 0

    async with httpx.AsyncClient(
        base_url=settings.OLLAMA_BASE_URL, timeout=120.0
    ) as client:
        for case in CASES:
            local = counter.count_messages(
                [Message.model_validate(m) for m in case.messages]
            ).total
            actual = await prompt_eval_count(
                client, settings.OLLAMA_MODEL, case.messages
            )

            error = local - actual
            drifted = actual != case.llama_total
            if error or drifted:
                mismatches += 1

            flag = ""
            if error:
                flag = "   <-- MISMATCH"
            elif drifted:
                flag = "   <-- DRIFT"

            print(
                f"{case.label:<34} {local:>6} {actual:>7} "
                f"{case.llama_total:>7} {error:>+6}{flag}"
            )

    print()
    if mismatches:
        print(f"FAIL: {mismatches}/{len(CASES)} cases disagree.")
        return 1

    print(f"OK: {len(CASES)}/{len(CASES)} prompts counted exactly.")
    print(json.dumps({"cases": len(CASES), "max_abs_error": 0}))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
