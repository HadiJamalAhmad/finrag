"""The model contract: every preset in MODEL_REGISTRY, whatever its provider, behaves the
same way behind the two calls the app makes. Offline: a fake HTTP layer answers in each
provider's own wire format.

The calls (the "port"):
- answer.generate(prompt, settings) -> Generation   (the one-shot answer)
- agent.chat_model_for(settings).chat(messages, tools) -> assistant message   (the agent)

What every preset must do, checked once per preset:
1. An answer comes back as text, with the model's reasoning kept out of it.
2. An answer cut at the output limit is reported as cut ("length"), never as finished.
3. A tool call comes back as {"function": {"name", "arguments"}}; arguments are a dict
   or a JSON string of one (tools.py accepts both).
4. A chat turn cut at the limit has empty content, so the agent refuses it.
5. Usage is counted under the preset's name, one call per request.
6. A preset whose configuration is missing is "unavailable" in GET /models, and calling
   it raises ProviderNotConfigured naming the variable (503), never an obscure error.
7. A credential is only ever sent to the host it belongs to.

A new preset is covered as soon as it is added to the registry. A new provider needs a
wire format in WIRE below; until then its tests fail with an explicit message.
"""

from __future__ import annotations

import json
from dataclasses import replace
from urllib.parse import urlparse

import httpx
import pytest

from finrag import agent, models, providers
from finrag import answer as ans
from finrag.config import Settings

KEYS = {"openai": "sk-openai-test", "anthropic": "sk-ant-test", "vllm": "vk-vllm-test"}
# OpenAI-compatible presets read their key by name (key_env) from the environment.
ENV_KEYS = {p.key_env: f"sk-{p.key_env.lower()}-test"
            for p in models.MODEL_REGISTRY.values() if p.key_env}
S = Settings(sec_user_agent="x y@z", min_score=0.55, gpu="L4",
             openai_api_key=KEYS["openai"], anthropic_api_key=KEYS["anthropic"],
             vllm_api_key=KEYS["vllm"], vllm_url="http://vllm.test:8000/v1",
             ollama_url="http://ollama.test:11434")
# Each credential may only travel to its own host (rule 7).
KEY_HOST = {KEYS["openai"]: "api.openai.com", KEYS["anthropic"]: "api.anthropic.com",
            KEYS["vllm"]: "vllm.test",
            **{ENV_KEYS[p.key_env]: urlparse(p.base_url).hostname
               for p in models.MODEL_REGISTRY.values() if p.key_env}}

ANSWER, REASONING = "A supplier [1].", "let me check the filing"
TOOLS = [{"type": "function", "function": {"name": "calculate", "description": "math",
                                           "parameters": {"type": "object"}}}]
ASK = [{"role": "system", "content": "rules"}, {"role": "user", "content": "2 - 1?"}]


# ---------------------------------------------------------------- wire formats
def _ollama(scenario: str, path: str) -> dict:
    counts = {"prompt_eval_count": 10, "eval_count": 5, "total_duration": 1_000_000_000}
    if path.endswith("/api/generate"):
        text = {"ok": f"<think>{REASONING}</think>{ANSWER}", "cut": "A suppl"}[scenario]
        return {"response": text, "thinking": REASONING,
                "done_reason": "length" if scenario == "cut" else "stop", **counts}
    msg = {"role": "assistant", "content": "", "thinking": REASONING}
    if scenario == "tool":
        msg["tool_calls"] = [{"function": {"name": "calculate",
                                           "arguments": {"expression": "2 - 1"}}}]
    else:
        msg["content"] = {"ok": ANSWER, "cut": "A suppl"}[scenario]
    return {"message": msg, "done_reason": "length" if scenario == "cut" else "stop", **counts}


def _openai_compatible(scenario: str, path: str) -> dict:
    # reasoning_content: where OpenAI-compatible reasoning models (e.g. GLM) put it.
    msg = {"role": "assistant", "content": None, "reasoning_content": REASONING}
    if scenario == "tool":
        msg["tool_calls"] = [{"id": "x1", "type": "function", "function": {
            "name": "calculate", "arguments": json.dumps({"expression": "2 - 1"})}}]
    else:
        msg["content"] = {"ok": ANSWER, "cut": "A suppl"}[scenario]
    finish = {"ok": "stop", "cut": "length", "tool": "tool_calls"}[scenario]
    return {"choices": [{"message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def _anthropic(scenario: str, path: str) -> dict:
    blocks = [{"type": "thinking", "thinking": REASONING}]
    if scenario == "tool":
        blocks.append({"type": "tool_use", "id": "t1", "name": "calculate",
                       "input": {"expression": "2 - 1"}})
    else:
        blocks.append({"type": "text", "text": {"ok": ANSWER, "cut": "A suppl"}[scenario]})
    stop = {"ok": "end_turn", "cut": "max_tokens", "tool": "tool_use"}[scenario]
    return {"content": blocks, "stop_reason": stop,
            "usage": {"input_tokens": 10, "output_tokens": 5}}


WIRE = {"ollama": _ollama, "vllm": _openai_compatible, "openai": _openai_compatible,
        "anthropic": _anthropic, "openai-compatible": _openai_compatible}


class _Resp:
    def __init__(self, body: dict):
        self._body = body

    def raise_for_status(self):
        return self

    def json(self):
        return self._body


@pytest.fixture(autouse=True)
def env_keys(monkeypatch):
    for env, value in ENV_KEYS.items():
        monkeypatch.setenv(env, value)


@pytest.fixture
def wire(monkeypatch):
    """Answer every httpx.post in the provider's own format; record what was sent."""
    state = {"scenario": "ok", "provider": None, "sent": []}

    def fake_post(url, json=None, timeout=None, headers=None):
        state["sent"].append((url, json, headers or {}))
        fmt = WIRE.get(state["provider"])
        if fmt is None:
            raise AssertionError(f"no wire format for provider {state['provider']!r}: "
                                 "add one to WIRE in test_model_contract.py")
        return _Resp(fmt(state["scenario"], url))

    monkeypatch.setattr(httpx, "post", fake_post)
    return state


def _settings(name: str, wire: dict, scenario: str = "ok") -> Settings:
    preset = models.get(name)
    wire["provider"], wire["scenario"] = preset.provider, scenario
    return replace(S, model=name)


ALL = list(models.MODEL_REGISTRY)
NEEDS_CONFIG = [n for n, p in models.MODEL_REGISTRY.items() if p.provider != "ollama"]


# ---------------------------------------------------------------- the contract
@pytest.mark.parametrize("name", ALL)
def test_registry_entry_is_well_formed(name):
    p = models.MODEL_REGISTRY[name]
    assert p.name == name, "the registry key and the preset's name must match"
    assert p.provider in WIRE, f"unknown provider {p.provider!r}"
    if p.provider in models.SELF_HOSTED:
        assert p.usd_per_mtok is None, "self-hosted models are priced by GPU time"
    else:
        assert p.digest is None and p.usd_per_mtok, "hosted models are priced by tokens"


@pytest.mark.parametrize("name", ALL)
def test_1_5_an_answer_is_text_without_the_reasoning(name, wire):
    g = ans.generate("prompt", _settings(name, wire))
    assert g.text == ANSWER and REASONING not in g.text
    assert g.done_reason == "stop"
    assert (g.usage.model, g.usage.calls) == (name, 1)


@pytest.mark.parametrize("name", ALL)
def test_2_a_cut_answer_is_reported_as_cut(name, wire):
    g = ans.generate("prompt", _settings(name, wire, "cut"))
    assert g.done_reason == "length"
    assert models.unfinished(g.text, g.done_reason) == "the answer was cut at the output limit"


@pytest.mark.parametrize("name", ALL)
def test_3_5_a_tool_call_has_one_shape(name, wire):
    chat = agent.chat_model_for(_settings(name, wire, "tool"))
    reply = chat.chat(ASK, TOOLS)
    assert reply.get("role", "assistant") == "assistant"
    (call,) = reply["tool_calls"]
    fn = call["function"]
    args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
    assert fn["name"] == "calculate" and args == {"expression": "2 - 1"}
    assert (chat.usage.model, chat.usage.calls) == (name, 1)


@pytest.mark.parametrize("name", ALL)
def test_1_the_reasoning_never_goes_back_into_the_conversation(name, wire):
    reply = agent.chat_model_for(_settings(name, wire)).chat(ASK, TOOLS)
    assert reply["content"] == ANSWER
    assert REASONING not in json.dumps(reply)


@pytest.mark.parametrize("name", ALL)
def test_4_a_cut_chat_turn_has_empty_content(name, wire):
    reply = agent.chat_model_for(_settings(name, wire, "cut")).chat(ASK, TOOLS)
    assert reply["content"] == ""


@pytest.mark.parametrize("name", ALL)
def test_6_with_its_configuration_a_preset_is_available(name):
    assert providers.available(models.get(name), S)


@pytest.mark.parametrize("name", NEEDS_CONFIG)
def test_6_without_its_configuration_a_preset_is_unavailable_and_says_why(name, wire, monkeypatch):
    bare = replace(S, model=name, openai_api_key="", anthropic_api_key="", vllm_url="")
    for env in ENV_KEYS:
        monkeypatch.delenv(env)
    preset = models.get(name)
    wire["provider"] = preset.provider
    assert not providers.available(preset, bare)
    with pytest.raises(providers.ProviderNotConfigured, match=r"needs [A-Z_]+"):
        ans.generate("prompt", bare)
    with pytest.raises(providers.ProviderNotConfigured, match=r"needs [A-Z_]+"):
        agent.chat_model_for(bare)
    assert wire["sent"] == [], "nothing may be sent for an unconfigured preset"


@pytest.mark.parametrize("name", ALL)
def test_7_a_credential_only_goes_to_its_own_host(name, wire):
    s = _settings(name, wire)
    ans.generate("prompt", s)
    agent.chat_model_for(s).chat(ASK, TOOLS)
    assert wire["sent"], "the preset sent nothing"
    for url, _body, headers in wire["sent"]:
        host = urlparse(url).hostname
        for key, home in KEY_HOST.items():
            if any(key in str(v) for v in headers.values()):
                assert host == home, f"{name}: a {home} credential was sent to {host}"
