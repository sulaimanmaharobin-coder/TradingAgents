"""Structured output on Claude models that reject a forced tool_choice.

Opus 5.5, Fable 5.1 and Sonnet 5.5 refuse ``tool_choice`` any/tool, so the
default function-calling method only suggests the tool and long prompts come
back as prose (parsed result None, free-text fallback every run). Those models
use Claude's native JSON-schema output; the rest keep forced tool calling.
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel

from tradingagents.agents import schemas
from tradingagents.agents.structured import bind_structured, invoke_structured_or_freetext
from tradingagents.llm_clients.anthropic_client import AnthropicClient


class _Pick(BaseModel):
    rating: str


def _bound_kwargs(runnable):
    first = runnable.steps[0] if hasattr(runnable, "steps") else runnable
    return getattr(first, "kwargs", {})


@pytest.mark.unit
class TestAnthropicStructuredMethod:
    @pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-fable-5-1", "claude-sonnet-5-5",
                                       "claude-opus-5-6", "claude-sonnet-5-6"])
    def test_models_without_forced_tool_choice_use_json_schema(self, model):
        bound = AnthropicClient(model=model, api_key="x").get_llm().with_structured_output(_Pick)
        kwargs = _bound_kwargs(bound)
        assert "tool_choice" not in kwargs and "tools" not in kwargs
        assert kwargs.get("output_config", {}).get("format", {}).get("type") == "json_schema"

    @pytest.mark.parametrize("model", ["claude-sonnet-5", "claude-opus-5", "claude-haiku-4-5"])
    def test_other_models_keep_forced_tool_calling(self, model):
        bound = AnthropicClient(model=model, api_key="x").get_llm().with_structured_output(_Pick)
        assert _bound_kwargs(bound).get("tool_choice", {}).get("name") == "_Pick"

    def test_explicit_method_is_respected(self):
        llm = AnthropicClient(model="claude-opus-5-5", api_key="x").get_llm()
        assert "tools" in _bound_kwargs(llm.with_structured_output(_Pick, method="function_calling"))


def _reply_with(monkeypatch, llm, *messages):
    """Make ``llm`` answer with ``messages`` in turn, without a network call."""
    replies = iter(messages)
    monkeypatch.setattr(
        type(llm), "_generate",
        lambda self, *a, **k: ChatResult(generations=[ChatGeneration(message=next(replies))]),
    )


@pytest.mark.unit
@pytest.mark.parametrize("content", [
    [],
    [{"type": "thinking", "thinking": "", "signature": "s"}],
    [{"type": "text", "text": '{"rating": "Bu'}],
])
def test_schema_enforcement_failure_falls_back_to_free_text(monkeypatch, content):
    """5.6 models can end a 200 this way with the JSON empty, absent or cut short."""
    llm = AnthropicClient(model="claude-opus-5-6", api_key="x").get_llm()
    failed = AIMessage(content=content, response_metadata={"stop_reason": "schema_enforcement_failed"})
    _reply_with(monkeypatch, llm, failed, AIMessage(content="free text"))
    structured = bind_structured(llm, _Pick, "Test")
    assert invoke_structured_or_freetext(structured, llm, "hi", lambda p: p.rating, "Test") == "free text"


# Cut off inside the thesis: langchain's parser closes it into a valid decision.
_CUT_DECISION = '{"rating": "Buy", "executive_summary": "Buy now", "investment_thesis": "Because'


def _decide(monkeypatch, model, stop_reason, text):
    llm = AnthropicClient(model=model, api_key="x").get_llm()
    reply = AIMessage(content=text, response_metadata={"stop_reason": stop_reason})
    _reply_with(monkeypatch, llm, reply, AIMessage(content="free text"))
    structured = bind_structured(llm, schemas.PortfolioDecision, "Test")
    return invoke_structured_or_freetext(structured, llm, "hi", lambda d: d.rating.value, "Test")


@pytest.mark.unit
@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_cut_off_decision_falls_back_to_free_text_on_5_6(monkeypatch, model, stop_reason):
    assert _decide(monkeypatch, model, stop_reason, _CUT_DECISION) == "free text"


@pytest.mark.unit
@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
def test_finished_decision_is_used_on_5_6(monkeypatch, model):
    assert _decide(monkeypatch, model, "end_turn", _CUT_DECISION + '"}') == "Buy"


@pytest.mark.unit
@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_earlier_models_keep_their_behaviour_on_a_cut_off_decision(monkeypatch, stop_reason):
    assert _decide(monkeypatch, "claude-opus-5-5", stop_reason, _CUT_DECISION) == "Buy"


@pytest.mark.unit
def test_plain_text_cut_off_at_the_token_limit_is_still_returned_on_5_6(monkeypatch):
    llm = AnthropicClient(model="claude-opus-5-6", effort="low", api_key="x").get_llm()
    _reply_with(monkeypatch, llm, AIMessage(content="partial", response_metadata={"stop_reason": "max_tokens"}))
    assert llm.invoke("hi").content == "partial"


@pytest.mark.unit
def test_replayed_tool_loop_history_holds_no_thinking_block(monkeypatch):
    """A 5.6 model rejects a thinking block whose earlier context was edited; none is ever sent back."""
    llm = AnthropicClient(model="claude-sonnet-5-6", api_key="x").get_llm()
    call = {"type": "tool_use", "id": "t1", "name": "f", "input": {}}
    _reply_with(monkeypatch, llm, AIMessage(
        content=[{"type": "thinking", "thinking": "", "signature": "s"},
                 {"type": "redacted_thinking", "data": "d"},
                 {"type": "text", "text": "checking"}, call],
        tool_calls=[{"id": "t1", "name": "f", "args": {}}],
    ))
    reply = llm.invoke("hi")
    sent = llm._get_request_payload([HumanMessage("hi"), reply, ToolMessage("ok", tool_call_id="t1")])
    assert [b["type"] for b in sent["messages"][1]["content"]] == ["text", "tool_use"]


@pytest.mark.unit
@pytest.mark.parametrize("schema", [
    schemas.ResearchPlan, schemas.TraderProposal, schemas.PortfolioDecision, schemas.SentimentReport,
])
def test_agent_schemas_have_no_dictionary_fields(schema):
    """In json_schema mode a dictionary field can come back empty without an error."""
    spec = schema.model_json_schema()
    fields = [f for part in (spec, *spec.get("$defs", {}).values()) for f in part.get("properties", {}).values()]
    assert fields
    for field in fields:
        for option in (field, *field.get("anyOf", [])):
            assert option.get("type") != "object" and "additionalProperties" not in option
