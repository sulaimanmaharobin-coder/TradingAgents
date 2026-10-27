"""Prompt caching goes on tool-loop calls only, never on one-shot prompts."""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from tradingagents.llm_clients.anthropic_client import AnthropicClient

MSGS = [SystemMessage("You are an analyst."), HumanMessage("Report on NVDA.")]


@tool
def get_price(ticker: str) -> str:
    """Latest price for a ticker."""
    return "1"


class Verdict(BaseModel):
    action: str


def _llm(monkeypatch, env=None, **kw):
    if env is None:
        monkeypatch.delenv("TRADINGAGENTS_ANTHROPIC_CACHE", raising=False)
    else:
        monkeypatch.setenv("TRADINGAGENTS_ANTHROPIC_CACHE", env)
    return AnthropicClient(kw.pop("model", "claude-opus-5-5"), api_key="test", **kw).get_llm()


def _payload(runnable):
    # bind_tools returns a RunnableBinding: build the payload with its kwargs
    return runnable.bound._get_request_payload(MSGS, **runnable.kwargs)


def test_tool_loop_is_cached(monkeypatch):
    p = _payload(_llm(monkeypatch).bind_tools([get_price]))
    assert p["cache_control"] == {"type": "ephemeral"}


def test_one_shot_prompt_is_not_cached(monkeypatch):
    assert "cache_control" not in _llm(monkeypatch)._get_request_payload(MSGS)


def test_forced_tool_structured_output_is_not_cached(monkeypatch):
    llm = _llm(monkeypatch, model="claude-sonnet-5")
    p = _payload(llm.bind_tools([Verdict], tool_choice="Verdict"))
    assert "cache_control" not in p


def test_switch_off(monkeypatch):
    p = _payload(_llm(monkeypatch, env="0").bind_tools([get_price]))
    assert "cache_control" not in p


def test_custom_base_url_not_cached(monkeypatch):
    p = _payload(_llm(monkeypatch, base_url="https://proxy.example").bind_tools([get_price]))
    assert "cache_control" not in p
