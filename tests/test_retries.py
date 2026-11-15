"""Retry real provider failures without live network, model, GPU or sleep calls."""
from datetime import datetime, timezone
from email.utils import format_datetime
import json
from types import SimpleNamespace

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError
from llm_fixtures import mock_http
import pytest

from memopt.agents import create_model
from memopt.budget import Budget, BudgetExceeded
from memopt.config import load_config
from memopt.retrying import is_transient, retry_delay, retry_settings


def reply():
    return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20))


def http_error(code, headers=None):
    response = httpx.Response(code, headers=headers, request=httpx.Request('POST', 'https://fixture.invalid'))
    return APIStatusError('sensitive provider text must not be logged', response=response, body=None)


@pytest.fixture
def no_wait(monkeypatch):
    waits = []
    monkeypatch.setattr('memopt.budget.time.sleep', waits.append)
    monkeypatch.setattr('memopt.retrying.random.uniform', lambda low, high: high)
    return waits


def test_transient_requests_retry_same_input_and_count_every_attempt(no_wait):
    events, checkpoints, calls = [], [], []
    config = load_config()
    messages = [{'role': 'user', 'content': 'same task'}]

    def generate(received, **kwargs):
        calls.append((received, kwargs))
        if len(calls) < 3:
            raise TimeoutError('sensitive provider text must not be logged')
        return reply()

    budget = Budget(config, checkpoint=checkpoints.append,
                    event=lambda kind, **fields: events.append({'kind': kind, **fields}))
    budget.model_context = {'round': 2, 'agent': 'fixer'}
    budget.guard_model(SimpleNamespace(generate=generate)).generate(messages)
    assert len(calls) == 3
    assert all(call[0] is messages for call in calls)
    assert no_wait == [1, 3]
    usage = budget.snapshot()
    assert usage['llm_calls'] == 3 and usage['llm_retries'] == 2 and usage['llm_failed_attempts'] == 2
    assert usage['input_tokens'] == 10 and usage['output_tokens'] == 20
    assert checkpoints[-1]['llm_calls'] == 3
    assert [e['kind'] for e in events] == ['llm_request_failed', 'llm_retry', 'llm_request_failed', 'llm_retry', 'llm_response']
    assert all(e['round'] == 2 and e['agent'] == 'fixer' for e in events)
    assert [e['call_index'] for e in events if e['kind'] == 'llm_request_failed'] == [1, 2]
    assert 'sensitive provider text' not in json.dumps(events)


@pytest.mark.parametrize('code', [408, 429, 500, 502, 503, 504, 599])
def test_transient_status_codes(code):
    assert is_transient(http_error(code))


@pytest.mark.parametrize('code', [400, 401, 403, 404, 409, 422])
def test_invalid_requests_and_authentication_errors_are_not_retried(no_wait, code):
    error = http_error(code)
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        raise error

    budget = Budget(load_config())
    with pytest.raises(APIStatusError) as caught:
        budget.guard_model(SimpleNamespace(generate=generate)).generate()
    assert caught.value is error
    assert len(calls) == 1 and not no_wait
    assert budget.snapshot()['llm_retries'] == 0


@pytest.mark.parametrize('error', [
    TimeoutError(), ConnectionError(), httpx.ReadTimeout('timeout'),
    httpx.ConnectError('connect'), httpx.RemoteProtocolError('disconnected'),
    APITimeoutError(request=httpx.Request('POST', 'https://fixture.invalid')),
    APIConnectionError(request=httpx.Request('POST', 'https://fixture.invalid')),
])
def test_transport_failures_are_retryable(error):
    assert is_transient(error)


@pytest.mark.parametrize('error', [ValueError('bad arguments'), RuntimeError('code bug'), BudgetExceeded('limit')])
def test_local_errors_are_not_transient(error):
    assert not is_transient(error)


def test_exhausted_retries_raise_the_original_failure(no_wait):
    error = TimeoutError('endpoint unavailable')
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        raise error

    budget = Budget(load_config())
    with pytest.raises(TimeoutError) as caught:
        budget.guard_model(SimpleNamespace(generate=generate)).generate()
    assert caught.value is error
    assert len(calls) == 3 and no_wait == [1, 3]
    assert budget.snapshot()['llm_failed_attempts'] == 3


def test_retries_can_be_disabled(no_wait):
    config = load_config(overrides={'model': {'retries': {'enabled': False}}})
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        raise TimeoutError()

    budget = Budget(config)
    with pytest.raises(TimeoutError):
        budget.guard_model(SimpleNamespace(generate=generate)).generate()
    assert len(calls) == 1 and not no_wait


def test_retry_after_is_honored_even_above_backoff_cap(no_wait):
    policy = retry_settings({'retries': {'max_delay_seconds': 4}})
    assert retry_delay(policy, 1, http_error(429, {'Retry-After': '35'})) == 35
    assert retry_delay(policy, 20, TimeoutError()) == 4


def test_retry_after_date_and_invalid_headers(no_wait, monkeypatch):
    monkeypatch.setattr('memopt.retrying.time.time', lambda: 1000)
    date = format_datetime(datetime.fromtimestamp(1011, timezone.utc), usegmt=True)
    policy = retry_settings({})
    assert retry_delay(policy, 1, http_error(503, {'Retry-After': date})) == 11
    for invalid in ['not a date', '-1', 'nan', 'inf']:
        assert retry_delay(policy, 1, http_error(429, {'Retry-After': invalid})) == 2


def test_equal_jitter_stays_within_exponential_bounds(monkeypatch):
    monkeypatch.setattr('memopt.retrying.random.uniform', lambda low, high: low)
    policy = retry_settings({})
    assert [retry_delay(policy, attempt, TimeoutError()) for attempt in [1, 2, 3, 100]] == [1, 2, 4, 15]


@pytest.mark.parametrize('wall_limit', [30, None])
def test_call_budget_prevents_retry_and_unnecessary_wait(no_wait, wall_limit):
    config = load_config(overrides={'limits': {'max_llm_calls': 1, 'max_wall_minutes': wall_limit}})
    budget = Budget(config)

    def generate(**kwargs):
        raise TimeoutError()

    with pytest.raises(BudgetExceeded, match='llm_calls'):
        budget.guard_model(SimpleNamespace(generate=generate)).generate()
    assert budget.snapshot()['llm_calls'] == 1 and not no_wait


def test_wall_budget_prevents_backoff_that_will_not_fit(no_wait):
    config = load_config(overrides={'limits': {'max_wall_minutes': 1 / 60}})
    budget = Budget(config)

    def generate(**kwargs):
        raise TimeoutError()

    with pytest.raises(BudgetExceeded, match='Wall-time'):
        budget.guard_model(SimpleNamespace(generate=generate)).generate()
    assert budget.snapshot()['llm_calls'] == 1 and not no_wait


@pytest.mark.parametrize('wall_limit', [30, None])
def test_cost_budget_prevents_retry(no_wait, wall_limit):
    config = load_config(overrides={'limits': {'max_wall_minutes': wall_limit}})
    budget = Budget(config)

    def generate(**kwargs):
        budget.usage['cost_usd'] = config['limits']['max_cost_usd']
        raise TimeoutError()

    with pytest.raises(BudgetExceeded, match='cost budget'):
        budget.guard_model(SimpleNamespace(generate=generate)).generate()
    assert budget.snapshot()['llm_calls'] == 1 and not no_wait


def test_each_attempt_timeout_is_capped_by_remaining_wall_budget(no_wait, monkeypatch):
    now = [0.0]
    monkeypatch.setattr('memopt.budget.time.monotonic', lambda: now[0])
    monkeypatch.setattr('memopt.budget.time.sleep', lambda delay: now.__setitem__(0, now[0] + delay))
    config = load_config(overrides={'model': {'timeout': 600}, 'limits': {'max_wall_minutes': 10}})
    budget = Budget(config, usage={'elapsed_seconds': 550})
    timeouts = []

    def generate(**kwargs):
        timeouts.append(kwargs['timeout'])
        if len(timeouts) == 1:
            now[0] += 20
            raise TimeoutError()
        return reply()

    budget.guard_model(SimpleNamespace(generate=generate)).generate()
    assert timeouts == [50, 29]
    assert budget.snapshot()['elapsed_seconds'] == 571


def test_unlimited_wall_time_retains_request_timeout_retries_and_elapsed_usage(no_wait, monkeypatch):
    now = [0.0]
    monkeypatch.setattr('memopt.budget.time.monotonic', lambda: now[0])
    monkeypatch.setattr('memopt.budget.time.sleep', lambda delay: now.__setitem__(0, now[0] + delay))
    config = load_config(overrides={'model': {'timeout': 600}, 'limits': {'max_wall_minutes': None}})
    budget = Budget(config, usage={'elapsed_seconds': 1801})
    timeouts = []

    def generate(**kwargs):
        timeouts.append(kwargs['timeout'])
        if len(timeouts) == 1:
            now[0] += 600
            raise TimeoutError()
        return reply()

    budget.guard_model(SimpleNamespace(generate=generate)).generate()
    assert timeouts == [600, 600]
    assert budget.snapshot()['elapsed_seconds'] == 2402
    assert budget.snapshot()['llm_calls'] == 2
    assert budget.snapshot()['llm_retries'] == 1


def test_server_backoff_checks_budget_during_wait(no_wait, monkeypatch):
    now = [0.0]
    monkeypatch.setattr('memopt.budget.time.monotonic', lambda: now[0])
    monkeypatch.setattr('memopt.budget.time.sleep', lambda delay: now.__setitem__(0, now[0] + 100))
    config = load_config(overrides={'limits': {'max_wall_minutes': 1}})
    budget = Budget(config)

    def generate(**kwargs):
        raise http_error(429, {'Retry-After': '20'})

    with pytest.raises(BudgetExceeded, match='Wall-time'):
        budget.guard_model(SimpleNamespace(generate=generate)).generate()
    assert budget.snapshot()['llm_calls'] == 1


def test_fixed_step_backoff_is_linear_without_jitter(monkeypatch):
    monkeypatch.setattr('memopt.retrying.random.uniform', lambda low, high: pytest.fail('no jitter expected'))
    policy = retry_settings({'retries': {'initial_delay_seconds': 1, 'delay_step_seconds': 2, 'max_delay_seconds': 30}})
    assert [retry_delay(policy, attempt, TimeoutError()) for attempt in [1, 2, 3, 4, 100]] == [1, 3, 5, 7, 30]
    assert retry_delay(policy, 1, http_error(429, {'Retry-After': '35'})) == 35


def test_default_config_uses_fixed_step_backoff():
    policy = retry_settings(load_config()['model'])
    assert [retry_delay(policy, attempt, TimeoutError()) for attempt in [1, 2, 3, 4]] == [1, 3, 5, 7]


@pytest.mark.parametrize('settings', [
    None, [], {'enabled': 'true'}, {'enabled': 1}, {'max_attempts': 0}, {'max_attempts': True},
    {'max_attempts': 1.5}, {'initial_delay_seconds': 0}, {'initial_delay_seconds': float('nan')},
    {'max_delay_seconds': float('inf')}, {'max_delay_seconds': 0.5}, {'max_retries': 3},
    {'delay_step_seconds': 0}, {'delay_step_seconds': True}, {'delay_step_seconds': float('nan')},
])
def test_invalid_retry_configuration_is_rejected(settings):
    with pytest.raises(ValueError, match='model.retries'):
        load_config(overrides={'model': {'retries': settings}})


def test_older_configs_get_enabled_defaults():
    config = load_config()
    del config['model']['retries']
    assert retry_settings(config['model'])['enabled']
    assert retry_settings(config['model'])['max_attempts'] == 3


@pytest.mark.parametrize('failure', ['timeout', 'rate_limit'])
def test_native_deepinfra_adapter_recovers_with_counted_sdk_requests(no_wait, monkeypatch, failure):
    monkeypatch.setenv('MEMOPT_RETRY_TEST_KEY', 'test-only')
    config = load_config(overrides={'model': {'api_key_env': 'MEMOPT_RETRY_TEST_KEY', 'api_base': 'https://fixture.invalid/v1'}})
    model = create_model(config)
    requests, events = [], []

    def serve(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            if failure == 'timeout':
                raise httpx.ReadTimeout('temporary timeout', request=request)
            return httpx.Response(429, headers={'Retry-After': '3'}, json={'error': {'message': 'temporary rate limit'}})
        return httpx.Response(200, json={
            'id': 'fixture', 'object': 'chat.completion', 'created': 0, 'model': 'fixture',
            'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'ok'}}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 20, 'total_tokens': 30},
        })

    budget = Budget(config, event=lambda kind, **fields: events.append({'kind': kind, **fields}))
    mock_http(monkeypatch, serve)
    response = budget.guard_model(model).generate([{'role': 'user', 'content': 'same task'}])
    assert response.choices[0].message.content == 'ok'
    assert len(requests) == 2 and requests[0] == requests[1]
    assert budget.snapshot()['llm_calls'] == 2 and budget.snapshot()['llm_retries'] == 1
    assert no_wait == ([1] if failure == 'timeout' else [3])
    assert events[0]['kind'] == 'llm_request_failed'


def _completion(content='ok'):
    return {'id': 'fixture', 'object': 'chat.completion', 'created': 0, 'model': 'fixture',
            'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {
                'role': 'assistant', 'content': content, 'reasoning_content': 'Streamed reasoning.'}}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 20, 'total_tokens': 30}}


def test_streaming_uses_no_progress_timeout_and_retries_a_stall_after_partial_data(no_wait, monkeypatch):
    from llm_fixtures import as_event_stream
    monkeypatch.setenv('MEMOPT_STREAM_TEST_KEY', 'test-only')
    config = load_config(overrides={'model': {'api_key_env': 'MEMOPT_STREAM_TEST_KEY',
                                             'api_base': 'https://fixture.invalid/v1'}})
    assert config['model']['stream'] is True and config['model']['timeout'] == 120
    model = create_model(config)
    requests, timeouts, events = [], [], []

    class StalledStream(httpx.SyncByteStream):
        def __init__(self, request):
            self.request = request

        def __iter__(self):
            # Some reasoning arrives, then the provider goes silent.
            yield as_event_stream(_completion()).split('\n\n')[0].encode() + b'\n\n'
            raise httpx.ReadTimeout('no data within the read timeout', request=self.request)

    def serve(request):
        requests.append(json.loads(request.content))
        timeouts.append(request.extensions['timeout']['read'])
        if len(requests) == 1:
            return httpx.Response(200, headers={'content-type': 'text/event-stream'}, stream=StalledStream(request))
        return httpx.Response(200, json=_completion('done'))

    budget = Budget(config, event=lambda kind, **fields: events.append({'kind': kind, **fields}))
    mock_http(monkeypatch, serve)
    response = budget.guard_model(model).generate([{'role': 'user', 'content': 'same task'}])
    assert response.choices[0].message.content == 'done'
    assert response.choices[0].message.reasoning_content == 'Streamed reasoning.'
    assert all(r['stream'] is True and r['stream_options'] == {'include_usage': True} for r in requests)
    assert timeouts == [120, 120]
    assert [e['kind'] for e in events] == ['llm_request_failed', 'llm_retry', 'llm_response']
    assert events[0]['status_code'] == 408 and events[0]['retryable']
    assert no_wait == [1]
    assert budget.snapshot()['input_tokens'] == 10 and budget.snapshot()['output_tokens'] == 20


def test_streaming_deadline_follows_remaining_wall_budget():
    seen = []
    config = load_config(overrides={'limits': {'max_wall_minutes': 10}})
    budget = Budget(config)
    model = SimpleNamespace(generate=lambda *args, **kwargs: seen.append(kwargs) or reply())
    budget.guard_model(model).generate([])
    assert 0 < seen[0]['deadline_seconds'] <= 600 and seen[0]['timeout'] == 120

    seen.clear()
    unlimited = Budget(load_config(overrides={'limits': {'max_wall_minutes': None}}))
    unlimited.guard_model(SimpleNamespace(generate=lambda *args, **kwargs: seen.append(kwargs) or reply())).generate([])
    assert 'deadline_seconds' not in seen[0]


def test_stream_that_outlives_its_deadline_is_stopped(monkeypatch):
    from memopt.agents import LLMModel
    clock = iter([0.0, 5.0, 50.0])
    monkeypatch.setattr('memopt.agents.time.monotonic', lambda: next(clock))
    monkeypatch.setattr('litellm.completion', lambda **request: iter(['chunk-1', 'chunk-2']))
    with pytest.raises(TimeoutError, match='wall-time'):
        LLMModel(stream=True, model='fixture').generate([], deadline_seconds=30)


def test_saved_configs_without_stream_keep_whole_request_timeouts(monkeypatch):
    received = {}
    monkeypatch.setattr('memopt.agents.LLMModel', lambda **kwargs: received.update(kwargs))
    monkeypatch.setenv('MEMOPT_STREAM_TEST_KEY', 'test-only')
    config = load_config(overrides={'model': {'api_key_env': 'MEMOPT_STREAM_TEST_KEY'}})
    del config['model']['stream']
    create_model(config)
    assert 'stream' not in received


@pytest.mark.parametrize('value', ['yes', 1, {}])
def test_invalid_stream_setting_is_rejected(value):
    with pytest.raises(ValueError, match='model.stream'):
        load_config(overrides={'model': {'stream': value}})
