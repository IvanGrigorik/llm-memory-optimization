"""Exercise the project-owned LiteLLM loop with scripted, CPU-only model responses."""

import json

import pytest
from llm_fixtures import ScriptedModel as BaseScriptedModel
from memopt.tool_api import Tool, RoundNumber

from memopt.agents import build_agent, create_model, run_agent


class ScriptedModel(BaseScriptedModel):
    def __init__(self, responses):
        super().__init__(responses, input_tokens=3, output_tokens=2)


def valid_answer(answer, memory, agent):
    assert isinstance(answer, dict), "Expected a result object"
    assert answer.get("status") == "ok", "Invalid domain status"
    return True


def config(**kwargs):
    return {"verbosity": -1, **kwargs}


def test_native_tool_dispatch_and_task_message_are_used():
    observed = []
    read_kernel = Tool("read_kernel", "Read source", RoundNumber, lambda round: observed.append(round) or "1: float value = 1;")
    model = ScriptedModel([
        ("read_kernel", {"round": 2}),
        ("result", {"answer": {"status": "ok"}}),
    ])
    agent = build_agent("finder", model, [read_kernel], valid_answer, config())
    result = run_agent(agent, "finder", "# Rounds so far\nround abc123 ${keep_this}")

    assert result["state"] == "success"
    assert result["output"] == {"status": "ok"}
    assert observed == [2]
    messages = str(model.seen[0])
    assert "You are Finder" in messages
    assert "abc123" in messages
    assert "${keep_this}" in messages  # No custom placeholder interpolation.
    assert "final_answer" not in agent.tools
    assert result["token_usage"]["total_tokens"] == 10
    json.dumps(result)


def test_failed_final_answer_check_is_retried_by_framework():
    model = ScriptedModel([
        ("result", {"answer": {"status": "invalid"}}),
        ("result", {"answer": {"status": "ok"}}),
    ])
    agent = build_agent("finder", model, [], valid_answer, config())
    result = run_agent(agent, "finder", '')

    assert result["state"] == "success"
    assert len(model.seen) == 2
    assert "Invalid domain status" in str(model.seen[1])


def test_repair_uses_native_history_without_resetting_it():
    model = ScriptedModel([
        ("result", {"answer": {"status": "ok", "attempt": 1}}),
        ("result", {"answer": {"status": "ok", "attempt": 2}}),
    ])
    agent = build_agent("fixer", model, [], valid_answer, config())
    run_agent(agent, "fixer", "Edit the kernel of round diagnosis-one.")
    result = run_agent(agent, "fixer", "concrete failure", repair=True)

    assert result["output"]["attempt"] == 2
    assert "diagnosis-one" in str(model.seen[1])
    assert "concrete failure" in str(model.seen[1])
    assert "You are Fixer" in str(model.seen[1])
    assert result["token_usage"]["total_tokens"] == 10  # Native usage is cumulative on follow-up.


def test_max_steps_error_is_not_hidden_by_fallback_answer():
    model = ScriptedModel([
        ("result", {"answer": {"status": "invalid"}}),
        '{"status":"ok"}',  # Framework fallback after exhausting its step limit.
    ])
    agent = build_agent("finder", model, [], valid_answer, config(agent_steps={"finder": 1}))
    result = run_agent(agent, "finder", '')

    assert result["state"] == "max_steps_error"
    assert len(model.seen) == 1  # No fallback request beyond the configured limit.


def test_role_and_model_configuration_fail_before_network_calls():
    with pytest.raises(ValueError, match="model_id"):
        create_model({"model": {}})
    with pytest.raises(ValueError, match="Unknown agent role"):
        build_agent("manager", None, [], valid_answer, {})
    with pytest.raises(ValueError, match="cannot receive"):
        run_agent(None, "finder", "", repair=True)


def test_strategy_catalog_is_rendered_into_finder_and_fixer_system_prompts():
    from memopt.strategies import PROMPT_ROOT, StrategyGuidance

    guidance = StrategyGuidance({"Bank conflicts": {"profiling signature": "conflicts", "fix": "padding"}}, {}, PROMPT_ROOT)
    model = ScriptedModel([("result", {"answer": {"status": "ok"}})] * 3)
    finder = build_agent("finder", model, [], valid_answer, config(), prompt_root=PROMPT_ROOT, guidance=guidance)
    assert "## Bank conflicts" in finder.instructions and "padding" in finder.instructions
    assert "{{strategy_catalog}}" not in finder.instructions
    run_agent(finder, "finder", "rounds table", prompt_root=PROMPT_ROOT)
    assert "You are Finder" in str(model.seen[0]) and "base_round" in str(model.seen[0])
    fixer = build_agent("fixer", model, [], valid_answer, config(), prompt_root=PROMPT_ROOT, guidance=guidance)
    assert "## Bank conflicts" in fixer.instructions
    run_agent(fixer, "fixer", "Edit the kernel of round 0.", prompt_root=PROMPT_ROOT)
    run_agent(fixer, "fixer", "compiler failure", repair=True, prompt_root=PROMPT_ROOT)
    assert "You are Fixer" in str(model.seen[1])
    assert "built and checked your kernel, and it failed" in str(model.seen[2]) and "compiler failure" in str(model.seen[2])


def test_native_model_receives_only_provider_configuration(monkeypatch):
    received = {}

    def fake_model(**kwargs):
        received.update(kwargs)
        return object()

    monkeypatch.setattr("memopt.agents.LLMModel", fake_model)
    monkeypatch.setenv("MEMOPT_TEST_MODEL_KEY", "test-not-a-real-key")
    create_model({"model": {
        "model_id": "provider/model",
        "api_key_env": "MEMOPT_TEST_MODEL_KEY",
        "timeout": 12,
        "max_tokens": 1024,
        "input_cost_per_million": 4,
        "output_cost_per_million": 8,
    }})
    assert received["timeout"] == 12
    assert received["api_key"] == "test-not-a-real-key"
    assert "input_cost_per_million" not in received
    assert "output_cost_per_million" not in received


def test_multiple_tools_keep_ids_and_reasoning_and_validate_arguments():
    from llm_fixtures import response
    from pydantic import BaseModel, ConfigDict
    class Args(BaseModel):
        model_config = ConfigDict(strict=True, extra='forbid')
        value: int
    observed, requests = [], []
    tool = Tool('record', 'Record a value', Args, lambda value: observed.append(value) or value)
    calls = [{'id': str(i), 'type': 'function', 'function': {'name': name, 'arguments': args}}
             for i, (name, args) in enumerate([
                 ('record', '{"value": 1}'), ('record', '{"value": "2"}'),
                 ('missing', '{}'), ('record', '{'), ('record', '{"value": 3}')])]
    first = response('Tool turn; not a final result', calls)
    first.choices[0].message.reasoning_content = 'Saved provider reasoning'
    class Model:
        def generate(self, messages, **kwargs):
            requests.append(messages)
            return first if len(requests) == 1 else response('{"status":"ok"}')
    agent = build_agent('fixer', Model(), [tool], valid_answer, config())
    result = run_agent(agent, 'fixer', '')
    assert observed == [1, 3]
    results = [m for m in requests[1] if m['role'] == 'tool']
    assert [m['tool_call_id'] for m in results] == ['0', '1', '2', '3', '4']
    assert all('error' in json.loads(m['content']) for m in results[1:4])
    assert requests[1][2]['reasoning_content'] == 'Saved provider reasoning'
    assert len(result['steps'][1]['tool_results']) == 5
    assert result['tool_schemas'][0]['function']['name'] == 'record'
    assert result['state'] == 'success'


def test_bad_final_responses_consume_steps_before_success():
    model = ScriptedModel(['', 'not JSON', '42', '{"status":"ok"}'])
    result = run_agent(build_agent('finder', model, [], valid_answer, config()), 'finder', '')
    assert result['state'] == 'success'
    assert len(model.requests) == 4
    assert len([s for s in result['steps'] if s.get('error')]) == 3


def test_partial_trace_survives_provider_failure_and_budget_stop():
    from memopt.budget import BudgetExceeded
    for error in (RuntimeError('provider failure'), BudgetExceeded('budget exhausted')):
        saved = []
        model = ScriptedModel(['invalid JSON', error])
        agent = build_agent('fixer', model, [], valid_answer, config())
        with pytest.raises(type(error)):
            run_agent(agent, 'fixer', '', on_trace=saved.append)
        assert saved[-1]['state'] == ('stopped' if isinstance(error, BudgetExceeded) else 'failed')
        assert saved[-1]['steps'][1]['model_output'] == 'invalid JSON'
        assert saved[-1]['steps'][2]['model_input_messages'][-1]['role'] == 'user'
        assert saved[-1]['error'] == str(error)


def test_truncated_valid_json_is_not_accepted():
    from llm_fixtures import response
    reply = response('{"status":"ok"}')
    reply.choices[0].finish_reason = 'length'
    class Model:
        def generate(self, *args, **kwargs):
            return reply
    agent = build_agent('finder', Model(), [], valid_answer, config(agent_steps={'finder': 1}))
    assert run_agent(agent, 'finder', '')['state'] == 'max_steps_error'


def test_real_litellm_native_tool_round_trip_uses_exact_prompt(monkeypatch):
    import httpx
    from llm_fixtures import mock_http
    from memopt.config import load_config
    from memopt.budget import Budget
    monkeypatch.setenv('MEMOPT_TRANSPORT_KEY', 'synthetic-test-key')
    settings = load_config(overrides={'model': {'api_key_env': 'MEMOPT_TRANSPORT_KEY',
                                               'api_base': 'https://fixture.invalid/v1'}})
    requests = []
    def serve(request):
        payload = json.loads(request.content)
        requests.append(payload)
        message = {'role': 'assistant', 'content': '{"status":"ok"}'}
        if len(requests) == 1:
            message = {'role': 'assistant', 'content': None, 'reasoning_content': 'Inspect first.',
                       'tool_calls': [{'id': 'inspect-1', 'type': 'function', 'function': {
                           'name': 'read_kernel', 'arguments': '{"round":0}'}}]}
        return httpx.Response(200, json={
            'id': 'fixture', 'object': 'chat.completion', 'created': 0, 'model': 'fixture',
            'choices': [{'index': 0, 'finish_reason': 'tool_calls' if len(requests) == 1 else 'stop', 'message': message}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}})
    mock_http(monkeypatch, serve)
    observed = []
    tool = Tool('read_kernel', 'Read source', RoundNumber,
                lambda round: observed.append(round) or '1: // CUDA source')
    budget = Budget(settings)
    agent = build_agent('fixer', budget.guard_model(create_model(settings)), [tool], valid_answer, settings)
    result = run_agent(agent, 'fixer', 'Edit the kernel of round 0.')
    assert result['state'] == 'success'
    assert observed == [0]
    assert len(requests) == budget.snapshot()['llm_calls'] == 2
    assert requests[0]['messages'][0] == {'role': 'system', 'content': agent.instructions}
    assert requests[0]['tools'][0]['function']['name'] == 'read_kernel'
    assert requests[0]['tool_choice'] == 'auto'
    assert '_skip_mcp_handler' not in requests[0]
    assert requests[0]['model'] == 'deepseek-ai/DeepSeek-V4.1-Flash-1017'
    assert requests[1]['messages'][-1] == {'role': 'tool', 'tool_call_id': 'inspect-1', 'content': '1: // CUDA source'}
    assert requests[1]['messages'][-2]['reasoning_content'] == 'Inspect first.'
    assert 'synthetic-test-key' not in json.dumps(result)


def test_billed_response_is_saved_but_tools_do_not_execute_after_budget_stop():
    from llm_fixtures import response
    from memopt.config import load_config
    from memopt.budget import Budget, BudgetExceeded
    settings = load_config(overrides={'model': {'input_cost_per_million': 1, 'output_cost_per_million': 1},
                                     'limits': {'max_cost_usd': 0.000001}})
    observed, saved = [], []
    tool = Tool('read_kernel', 'Read source', RoundNumber, lambda round: observed.append(round))
    reply = response(calls=[{'id':'1','type':'function','function':{'name':'read_kernel','arguments':'{"round":0}'}}])
    class Model:
        def generate(self, *args, **kwargs):
            return reply
    agent = build_agent('finder', Budget(settings).guard_model(Model()), [tool], valid_answer, settings)
    with pytest.raises(BudgetExceeded):
        run_agent(agent, 'finder', '', on_trace=saved.append)
    assert not observed
    assert saved[-1]['state'] == 'stopped'
    assert saved[-1]['steps'][-1]['model_output_message']['tool_calls'][0]['id'] == '1'
    assert saved[-1]['token_usage']['total_tokens'] == 15


@pytest.mark.parametrize("content", [
    '```json\n["Bank conflicts"]\n```',
    'Evidence: three reads per element [see source].\n\n["Bank conflicts"]',
    'Summary of the analysis.\n\n```json\n["Bank conflicts"]\n```',
])
def test_fenced_or_prefixed_final_json_is_accepted(content):
    model = ScriptedModel([content])
    agent = build_agent("finder", model, [], lambda answer, *_: answer == ["Bank conflicts"], config())
    result = run_agent(agent, "finder", '')
    assert result["state"] == "success" and result["output"] == ["Bank conflicts"]
    assert result["steps"][-1]["final_answer_extracted"] is True


def test_missing_final_json_gets_explicit_format_feedback():
    from memopt.agents import FORMAT_REMINDER
    model = ScriptedModel(["I think bank conflicts are the issue.", '["Bank conflicts"]'])
    agent = build_agent("finder", model, [], lambda answer, *_: True, config())
    result = run_agent(agent, "finder", '')
    assert result["state"] == "success"
    assert "final_answer_extracted" not in result["steps"][-1]
    feedback = model.seen[1][-1]["content"]
    assert "no complete JSON value" in feedback and FORMAT_REMINDER in feedback
