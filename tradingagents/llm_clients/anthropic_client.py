import os
import re
from typing import Any

from langchain_anthropic import ChatAnthropic

from .base_client import BaseLLMClient, normalize_content
from .validators import validate_model

_PASSTHROUGH_KWARGS = (
    "timeout", "max_retries", "api_key", "max_tokens", "temperature",
    "callbacks", "http_client", "http_async_client", "effort",
)

# Anthropic's extended-thinking ``effort`` parameter is accepted by Opus 4.5+,
# Sonnet 4.6+, and the Claude 5 family (Sonnet 5, Opus 5.5, Fable 5). Sonnet 4.5 and any
# Haiku version 400 with ``"This model does not support the effort parameter"``
# (#831). Versions may be dotted (``opus-4-8``) or single-number (``sonnet-5``,
# ``fable-5``); the per-family minimum below is forward-compatible.
_EFFORT_EXACT = {
    "claude-mythos-preview",  # non-standard preview name; effort-capable
    "claude-mythos-5",        # Fable 5 twin (Project Glasswing); effort-capable
}
_EFFORT_MODEL = re.compile(r"^claude-(opus|sonnet|fable)-(\d+)(?:-(\d+))?$")
_EFFORT_MIN_VERSION = {"opus": (4, 5), "sonnet": (4, 6), "fable": (5, 0)}

# These models reject a forced ``tool_choice``, so langchain's default
# ``function_calling`` structured output only asks for the tool call; on long
# prompts the model answers in prose, the parser returns None and every
# structured agent drops to free text. Claude's native JSON-schema output is
# used instead. The 5.6 models are ours; the rest match langchain-anthropic 1.7.6.
_CLAUDE_5_6 = ("claude-opus-5-6", "claude-sonnet-5-6")
_NO_FORCED_TOOL_CHOICE = ("claude-fable-5-1", "claude-opus-5-5", "claude-sonnet-5-5", *_CLAUDE_5_6)

# langchain-anthropic 1.7.6 has no profile for the 5.6 models, so it would cap
# them at 4096 output tokens, and their always-on thinking counts against that.
# This is their real limit, the same value its profiles give Opus 5.5.
_CLAUDE_5_6_MAX_TOKENS = 128_000


def _supports_effort(model: str) -> bool:
    """Whether Anthropic accepts the ``effort`` parameter for this model."""
    model_lc = model.lower()
    if model_lc in _EFFORT_EXACT:
        return True
    match = _EFFORT_MODEL.match(model_lc)
    if not match:
        return False
    family = match.group(1)
    major = int(match.group(2))
    minor = int(match.group(3)) if match.group(3) else 0
    return (major, minor) >= _EFFORT_MIN_VERSION[family]


class NormalizedChatAnthropic(ChatAnthropic):
    """ChatAnthropic with normalized content output.

    Claude models with extended thinking or tool use return content as a
    list of typed blocks. This normalizes to string for consistent
    downstream handling.
    """

    # Automatic prompt caching, only where it pays. A cache write costs 1.25x
    # input and only a later call that repeats the same prefix reads it back
    # (0.05-0.1x). Analyst tool loops resend the whole growing conversation
    # each step, so they gain. One-shot prompts (debate turns, managers,
    # forced-tool structured output) never repeat a prefix and would only pay
    # the write premium, so they are left uncached.
    auto_cache: bool = False

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        choice = (payload.get("tool_choice") or {}).get("type")
        if self.auto_cache and payload.get("tools") and choice not in ("tool", "any"):
            payload.setdefault("cache_control", {"type": "ephemeral"})
        return payload

    def invoke(self, input, config=None, **kwargs):
        response = super().invoke(input, config, **kwargs)
        # Models after 5.5 can end a 200 with JSON that never matched the schema.
        # langchain's parser closes JSON that was cut short, so it would accept a
        # truncated decision; raise here and the caller falls back to free text.
        stop_reason = response.response_metadata.get("stop_reason")
        if stop_reason == "schema_enforcement_failed":
            raise ValueError("Claude's output did not match the schema (schema_enforcement_failed)")
        # A token limit or refusal cuts JSON short the same way. Checked on the
        # 5.6 models only, so results from earlier models stay as they were.
        if (
            "output_config" in kwargs
            and self.model.lower().startswith(_CLAUDE_5_6)
            and stop_reason != "end_turn"
        ):
            raise ValueError(f"Claude's structured output is incomplete (stop_reason: {stop_reason})")
        return normalize_content(response)

    def with_structured_output(self, schema, *, method=None, **kwargs):
        if method is None:
            method = "json_schema" if self.model.lower().startswith(_NO_FORCED_TOOL_CHOICE) else "function_calling"
        return super().with_structured_output(schema, method=method, **kwargs)


class AnthropicClient(BaseLLMClient):
    """Client for Anthropic Claude models."""

    def __init__(self, model: str, base_url: str | None = None, **kwargs):
        super().__init__(model, base_url, **kwargs)

    def get_llm(self) -> Any:
        """Return configured ChatAnthropic instance."""
        self.warn_if_unknown_model()
        llm_kwargs = {"model": self.model}

        if self.base_url:
            llm_kwargs["base_url"] = self.base_url

        for key in _PASSTHROUGH_KWARGS:
            if key not in self.kwargs:
                continue
            if key == "effort" and not _supports_effort(self.model):
                continue
            llm_kwargs[key] = self.kwargs[key]

        if self.model.lower().startswith(_CLAUDE_5_6):
            llm_kwargs.setdefault("max_tokens", _CLAUDE_5_6_MAX_TOKENS)
            llm_kwargs.pop("temperature", None)  # sampling parameters are a 400

        # Prompt caching for tool loops (see NormalizedChatAnthropic.auto_cache).
        # Direct Anthropic API only (a custom base_url proxy may reject it).
        # Off with TRADINGAGENTS_ANTHROPIC_CACHE=0.
        if not self.base_url and os.getenv("TRADINGAGENTS_ANTHROPIC_CACHE", "1") != "0":
            llm_kwargs["auto_cache"] = True

        return NormalizedChatAnthropic(**llm_kwargs)

    def validate_model(self) -> bool:
        """Validate model for Anthropic."""
        return validate_model("anthropic", self.model)
