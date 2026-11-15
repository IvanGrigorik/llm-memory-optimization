"""Reasoning request forwarding and selective provider-usage persistence."""
import json
from types import SimpleNamespace

import httpx
from llm_fixtures import mock_http
import pytest

from memopt.agents import create_model
from memopt.budget import Budget, BudgetExceeded
from memopt.config import load_config


def response(raw):
    usage = raw.get("usage", {}) if isinstance(raw, dict) else vars(raw.usage) if raw is not None else {}
    return SimpleNamespace(usage={"prompt_tokens": 30, "completion_tokens": 100, **usage})


@pytest.mark.parametrize("effort", ["none", "low", "medium", "high", None])
@pytest.mark.parametrize("provider", ["deepinfra", "other"])
def test_reasoning_effort_is_forwarded_to_native_adapter(monkeypatch, effort, provider):
    received = {}
    monkeypatch.setattr("memopt.agents.LLMModel",
                        lambda **kwargs: received.update(kwargs))
    monkeypatch.setenv("MEMOPT_TEST_KEY", "test-only")
    settings = load_config(overrides={"model": {"model_id": f"{provider}/model", "reasoning_effort": effort,
                                                "api_key_env": "MEMOPT_TEST_KEY"}})
    create_model(settings)
    if effort is None:
        assert "reasoning_effort" not in received
    else:
        assert received["reasoning_effort"] == effort


@pytest.mark.parametrize("effort", [True, 3, "invalid", {}])
def test_invalid_reasoning_effort_is_rejected(effort):
    with pytest.raises(ValueError, match="reasoning_effort"):
        load_config(overrides={"model": {"reasoning_effort": effort}})


def test_default_high_reaches_request_and_sdk_usage_is_tracked(monkeypatch):
    monkeypatch.setenv("MEMOPT_TEST_KEY", "test-only")
    config = load_config(overrides={"model": {"api_key_env": "MEMOPT_TEST_KEY"}})
    assert config["model"]["reasoning_effort"] == "high"
    requests = []
    def serve(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "fixture", "object": "chat.completion", "created": 0, "model": "fixture",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "4", "reasoning_content": "Provider reasoning fixture."}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 100, "total_tokens": 130,
                      "completion_tokens_details": {"reasoning_tokens": 80}},
            "api_key": "must-not-be-saved",
        })
    model = create_model(config)
    events = []
    budget = Budget(config, event=lambda kind, **fields: events.append({"kind": kind, **fields}))
    mock_http(monkeypatch, serve)
    budget.guard_model(model).generate([{"role": "user", "content": "What is two plus two?"}])
    assert requests[0]["reasoning_effort"] == "high"
    assert events[0]["reasoning_tokens"] == 80
    assert events[0]["reasoning_content"] == "Provider reasoning fixture."
    assert "must-not-be-saved" not in json.dumps(events)
    usage = budget.snapshot()
    assert usage["reasoning_tokens"] == 80
    assert usage["reasoning_tokens_reported_responses"] == 1
    assert usage["reasoning_tokens_missing_responses"] == 0
    expected_cost = (30 * config["model"]["input_cost_per_million"] + 100 * config["model"]["output_cost_per_million"]) / 1e6
    assert usage["cost_usd"] == pytest.approx(expected_cost)


@pytest.mark.parametrize("raw,expected", [
    ({"usage": {"completion_tokens_details": {"reasoning_tokens": 0}}}, 0),
    ({"usage": {"reasoning_tokens": 25}}, 25),
    (SimpleNamespace(usage=SimpleNamespace(completion_tokens_details=SimpleNamespace(reasoning_tokens=40))), 40),
    ({"usage": {}}, None),
    (None, None),
])
def test_reported_zero_and_missing_counts_are_distinct(raw, expected):
    events = []
    budget = Budget(load_config(), event=lambda kind, **fields: events.append(fields))
    budget.guard_model(SimpleNamespace(generate=lambda **kwargs: response(raw))).generate()
    assert events[0]["reasoning_tokens"] == expected
    assert events[0]["reasoning_tokens_reported"] is (expected is not None)
    assert budget.snapshot()["reasoning_tokens"] == expected
    assert budget.snapshot()["reasoning_tokens_missing_responses"] == int(expected is None)


def test_partial_reasoning_totals_survive_resume_and_budget_stop():
    config = load_config()
    config["limits"]["max_cost_usd"] = 0.000001
    events, checkpoints = [], []
    prior = {"reasoning_tokens": 17, "reasoning_tokens_reported_responses": 1,
             "reasoning_tokens_missing_responses": 2}
    budget = Budget(config, usage=prior, checkpoint=checkpoints.append,
                    event=lambda kind, **fields: events.append(fields))
    guarded = budget.guard_model(SimpleNamespace(generate=lambda **kwargs: response({"usage": {"reasoning_tokens": 5}})))
    with pytest.raises(BudgetExceeded, match="cost budget"):
        guarded.generate()
    assert events[0]["reasoning_tokens"] == 5
    assert checkpoints[-1]["reasoning_tokens"] == 22
    assert checkpoints[-1]["reasoning_tokens_reported_responses"] == 2
    assert checkpoints[-1]["reasoning_tokens_missing_responses"] == 2


@pytest.mark.parametrize("count", [-1, True, 2.5])
def test_invalid_reasoning_counts_are_not_saved_as_valid_totals(count):
    budget = Budget(load_config())
    model = budget.guard_model(SimpleNamespace(generate=lambda **kwargs: response({"usage": {"reasoning_tokens": count}})))
    with pytest.raises(BudgetExceeded, match="invalid reasoning token usage"):
        model.generate()
    assert budget.snapshot()["reasoning_tokens"] is None
