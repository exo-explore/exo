import re
from typing import Any

from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.worker.engines.mlx.models.kimi_k31.encoding import (
    CLOSE_TOKEN,
    OPEN_TOKEN,
    SEP_TOKEN,
    render_chat,
)

# Kimi K3.1's XTML thinking-effort accepts {"low", "high", "max"} (omitted = model default).
# "medium" is what EXO sends when thinking is on without an explicit effort override.
_EFFORT: dict[str, str | None] = {
    "minimal": "low",
    "low": "low",
    "medium": None,
    "high": "high",
    "xhigh": "max",
}

_THINK_OPEN = f"{OPEN_TOKEN}think{SEP_TOKEN}"
_THINK_CLOSE = f"{CLOSE_TOKEN}think{SEP_TOKEN}"
_THINK_BLOCK_RE = re.compile(
    re.escape(_THINK_OPEN) + r".*?" + re.escape(_THINK_CLOSE), re.DOTALL
)


def applies_to(task_params: TextGenerationTaskParams) -> bool:
    """For callers that don't know the loaded model's model_type."""
    model_lower = task_params.model.lower()
    return "kimi-k3.1" in model_lower or "kimi-k31" in model_lower


def reasoning_effort(task_params: TextGenerationTaskParams) -> str | None:
    effort = task_params.reasoning_effort
    if effort is None or effort == "none":
        return None
    return _EFFORT[effort]


def _strip_thinking_markers(content: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", content)
    return cleaned.replace(_THINK_OPEN, "").replace(_THINK_CLOSE, "")


def encode_prompt(
    formatted_messages: list[dict[str, Any]],
    task_params: TextGenerationTaskParams,
) -> str:
    """Render a conversation into Kimi K3.1's XTML prompt format."""
    messages = [dict(message) for message in formatted_messages]
    for message in messages:
        if message.get("role") == "assistant":
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = _strip_thinking_markers(content)

    thinking = task_params.enable_thinking is not False
    return render_chat(
        messages,
        tools=task_params.tools,
        add_generation_prompt=True,
        thinking=thinking,
        thinking_effort=reasoning_effort(task_params),
    )
