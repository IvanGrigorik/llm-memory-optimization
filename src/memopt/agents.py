"""Project-owned conversation loop over LiteLLM's native tool-calling API."""
from copy import deepcopy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import time

from dotenv import load_dotenv

from .budget import BudgetExceeded

PROMPT_ROOT = Path(__file__).with_name("memopt_prompts")
ROLES = {"finder", "fixer", "single_agent"}
RUNNER_VERSION = "finder-fixer-rounds-v1"


class LLMModel:
    def __init__(self, stream=False, **settings):
        self.stream = stream
        self.settings = settings

    def generate(self, messages, tools=None, deadline_seconds=None, **kwargs):
        from litellm import completion, stream_chunk_builder
        request = {**self.settings, **kwargs, "messages": messages, "stream": self.stream,
                   "num_retries": 0, "max_retries": 0}
        if tools:
            # This pinned LiteLLM release imports its optional MCP gateway for
            # every tools request. Our registry contains only local functions;
            # bypass that gateway and keep ordinary native tool-call transport.
            request.update(tools=tools, tool_choice="auto", _skip_mcp_handler=True)
        if not self.stream:
            return completion(**request)
        # Streaming turns the HTTP read timeout into a no-progress timeout: a
        # stalled request fails after `timeout` seconds without data, while a
        # long but healthy generation keeps running. The deadline bounds the
        # whole request by the remaining wall-time budget.
        request["stream_options"] = {"include_usage": True}
        started = time.monotonic()
        chunks = []
        stream = completion(**request)
        try:
            for chunk in stream:
                chunks.append(chunk)
                if deadline_seconds is not None and time.monotonic() - started > deadline_seconds:
                    raise TimeoutError("Streaming model request exceeded the remaining wall-time budget")
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
        response = stream_chunk_builder(chunks, messages=messages) if chunks else None
        if response is None:
            raise ConnectionError("Model stream ended without any response data")
        return response


def create_model(config):
    settings = config.get("model", {})
    model = settings.get("model_id")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Configure model.model_id before running an agent")
    timeout, max_tokens = float(settings.get("timeout", 120)), int(settings.get("max_tokens", 8192))
    if timeout <= 0 or max_tokens <= 0:
        raise ValueError("Model timeout and max_tokens must be positive")
    load_dotenv(dotenv_path=Path.cwd() / ".env", override=False)
    request = dict(model=model, timeout=timeout, max_tokens=max_tokens)
    # Saved configs from before streaming lack the key and keep whole-request timeouts.
    if settings.get("stream"):
        request["stream"] = True
    if settings.get("api_base"):
        request["api_base"] = settings["api_base"]
    if settings.get("api_key_env"):
        name = settings["api_key_env"]
        if not isinstance(name, str) or not os.environ.get(name):
            raise ValueError("The configured model credential environment variable is unset")
        request["api_key"] = os.environ[name]
    if settings.get("reasoning_effort") is not None and model.startswith("anthropic/"):
        # Anthropic's Messages API takes effort as output_config.effort; this LiteLLM release would
        # forward reasoning_effort verbatim, which the API rejects.
        request["output_config"] = {"effort": settings["reasoning_effort"]}
    elif settings.get("reasoning_effort") is not None:
        request["reasoning_effort"] = settings["reasoning_effort"]
        # New model IDs can precede LiteLLM's capability registry. Forward the
        # explicit user setting instead of silently dropping it.
        request["allowed_openai_params"] = ["reasoning_effort"]
    if model.startswith("deepinfra/"):
        # LiteLLM 1.108.3's custom-provider dispatch drops max_retries before
        # constructing the SDK client. The OpenAI route preserves zero retries.
        request["model"] = "openai/" + model.removeprefix("deepinfra/")
        request.setdefault("api_base", "https://api.deepinfra.com/v1/openai")
        request.setdefault("api_key", os.environ.get("DEEPINFRA_API_KEY"))
    return LLMModel(**request)


def _prompt(role, name, prompt_root=None):
    if role not in ROLES:
        raise ValueError(f"Unknown agent role: {role}")
    return ((prompt_root or PROMPT_ROOT) / role / name).read_text(encoding="utf-8")


@dataclass
class Agent:
    model: object
    tools: dict
    validator: object
    instructions: str
    max_steps: int
    prompt_root: Path
    messages: list = field(default_factory=list)
    trace: dict = field(default_factory=dict)
    # Single-agent conversations: stop after a tool call when this returns True,
    # answer a reply without tool calls with on_text(truncated) instead of
    # parsing a final JSON answer, and record each step's input messages only
    # once (later steps store input_message_count) so long traces stay linear.
    should_stop: object = None
    on_text: object = None
    full_inputs: bool = True


def agent_steps(config, role):
    return int(config.get("agent_steps", {}).get(role, {"finder": 50, "fixer": 50, "single_agent": 150}[role]))


def build_agent(role, model, tools, validator, config, prompt_root=None, guidance=None, system="system.md"):
    instructions = _prompt(role, system, prompt_root)
    if guidance is not None:
        instructions = guidance.system_prompt(instructions)
    steps = agent_steps(config, role)
    if steps < 1:
        raise ValueError("Agent step limits must be positive")
    return Agent(model, {tool.name: tool for tool in tools}, validator, instructions,
                 steps, prompt_root or PROMPT_ROOT)


FORMAT_REMINDER = ("Reply with only the required JSON value as your whole message: start with { or [, "
                   "with no explanation before or after it and no Markdown code fences.")
_FENCE = re.compile(r"```[A-Za-z]*[ \t]*\n?(.*?)```", re.S)


def parse_final(text):
    """Return (answer, extracted) from a final assistant message.

    Models often wrap the answer in a code fence or put a summary first. The
    JSON value itself must be complete; its contents are validated separately.
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("The final message was empty")
    try:
        return json.loads(text), False
    except json.JSONDecodeError:
        pass
    for block in reversed(_FENCE.findall(text)):
        try:
            return json.loads(block.strip()), True
        except json.JSONDecodeError:
            continue
    decoder = json.JSONDecoder()
    for start, character in enumerate(text):
        if character in "[{":
            try:
                value, end = decoder.raw_decode(text, start)
            except json.JSONDecodeError:
                continue
            if not text[end:].strip():
                return value, True
    raise ValueError("The final message contains no complete JSON value")


def _message(response):
    if not response.choices:
        raise ValueError("Model endpoint returned no choices")
    message = response.choices[0].message.model_dump(exclude_none=True)
    # Retain only conversation fields, including provider continuation data.
    return {k: v for k, v in message.items() if k in {
        "role", "content", "tool_calls", "reasoning_content", "thinking_blocks",
        "provider_specific_fields", "reasoning", "refusal", "annotations"}}


def run_agent(agent, role, message, repair=False, prompt_root=None, on_trace=None):
    """Run one task (or one repair follow-up) to a validated final JSON answer.

    `message` is the rendered task text appended after the role's input prompt.
    """
    if role not in ROLES:
        raise ValueError(f"Unknown agent role: {role}")
    if repair and role == "finder":
        raise ValueError("Finder cannot receive a candidate repair task")
    root = prompt_root or agent.prompt_root
    task = _prompt("fixer" if repair else role, "repair_input.md" if repair else "input.md", root)
    started = time.time()
    if not repair:
        agent.messages = [{"role": "system", "content": agent.instructions}]
        agent.trace = {"trace_version": 2, "runner": RUNNER_VERSION, "state": "running", "output": None,
                       "steps": [], "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                       "timing": {"start_time": started}}
    trace = agent.trace
    trace.update(state="running", output=None)
    schemas = [tool.schema for tool in agent.tools.values()]
    trace["tool_schemas"] = schemas
    agent.messages.append({"role": "user", "content": task.rstrip() + "\n\n" + message})
    trace["steps"].append({"task": task, "message": message, "repair": repair})

    def save():
        if on_trace:
            on_trace(deepcopy(trace))

    save()
    try:
        for _ in range(agent.max_steps):
            number = 1 + sum(s.get("step_number") is not None for s in trace["steps"])
            step = {"step_number": number, "timing": {"start_time": time.time()}}
            if agent.full_inputs or number == 1:
                step["model_input_messages"] = deepcopy(agent.messages)
            else:
                step["input_message_count"] = len(agent.messages)
            trace["steps"].append(step)
            save()
            budget_error = None
            try:
                response = agent.model.generate(deepcopy(agent.messages), tools=schemas)
            except BudgetExceeded as error:
                if not hasattr(error, "response"):
                    raise
                response, budget_error = error.response, error
            message = _message(response)
            step["model_output_message"] = deepcopy(message)
            step["model_output"] = message.get("content")
            usage = response.usage
            if usage is not None:
                step["token_usage"] = {"input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens,
                                       "total_tokens": usage.prompt_tokens + usage.completion_tokens}
                for key, value in step["token_usage"].items():
                    trace["token_usage"][key] += value
            agent.messages.append(message)
            if budget_error is not None:
                raise budget_error
            calls = message.get("tool_calls") or []
            step["tool_calls"] = deepcopy(calls)
            if calls:
                ids = [call.get("id") for call in calls]
                if any(not isinstance(cid, str) or not cid for cid in ids) or len(set(ids)) != len(ids):
                    raise ValueError("Model returned missing or duplicate tool call IDs")
                step["tool_results"] = []
                for call in calls:
                    function = call.get("function", {})
                    name = function.get("name")
                    try:
                        if name not in agent.tools:
                            raise ValueError(f"Unknown tool: {name}")
                        arguments = json.loads(function.get("arguments", ""))
                        if not isinstance(arguments, dict):
                            raise ValueError("Tool arguments must be a JSON object")
                        output = agent.tools[name](**arguments)
                        result = {"tool_call_id": call["id"], "name": name, "output": output}
                    except BudgetExceeded:
                        raise
                    except (ValueError, TypeError, KeyError, AssertionError) as error:
                        result = {"tool_call_id": call["id"], "name": name, "error": str(error)}
                    step["tool_results"].append(result)
                    payload = result.get("output") if "output" in result else {"error": result["error"]}
                    agent.messages.append({"role": "tool", "tool_call_id": call["id"],
                                           "content": payload if isinstance(payload, str) else json.dumps(payload)})
                    step["observations"] = json.dumps(step["tool_results"], ensure_ascii=False)
                    save()
                if agent.should_stop is not None and agent.should_stop():
                    trace.update(state="success", output={"stopped_by": "controller"})
            elif agent.on_text is not None:
                note = agent.on_text(response.choices[0].finish_reason in {"length", "content_filter"})
                step["error"] = note
                agent.messages.append({"role": "user", "content": note})
            else:
                try:
                    if response.choices[0].finish_reason in {"length", "content_filter"}:
                        raise ValueError("Response was truncated or filtered; provide a complete JSON result")
                    answer, extracted = parse_final(message.get("content"))
                    if extracted:
                        step["final_answer_extracted"] = True
                    if not isinstance(answer, (dict, list)):
                        raise ValueError("Final response must be a JSON object or array")
                    if agent.validator(answer, agent.messages, agent) is False:
                        raise ValueError("Final result rejected by the controller")
                    trace.update(state="success", output=answer)
                except (ValueError, TypeError, KeyError, AssertionError) as error:
                    step["error"] = str(error)
                    agent.messages.append({"role": "user", "content": "Result validation failed: " + str(error)
                                           + "\nContinue using tools if needed. " + FORMAT_REMINDER})
            step["timing"]["end_time"] = time.time()
            save()
            if trace["state"] == "success":
                break
        else:
            trace["state"] = "max_steps_error"
    except BaseException as error:
        trace["state"] = "stopped" if isinstance(error, (BudgetExceeded, KeyboardInterrupt)) else "failed"
        trace["error"] = str(error)
        if trace["steps"] and trace["steps"][-1].get("step_number") is not None:
            trace["steps"][-1].update(error=str(error))
            trace["steps"][-1]["timing"]["end_time"] = time.time()
        raise
    finally:
        trace["timing"]["end_time"] = time.time()
        trace["timing"]["duration"] = trace["timing"]["end_time"] - trace["timing"]["start_time"]
        save()
    return deepcopy(trace)
