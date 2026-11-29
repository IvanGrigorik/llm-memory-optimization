"""Standard completion responses and an HTTP transport fixture; no live services."""
from copy import deepcopy
import json

from litellm.types.utils import ModelResponse


def response(content=None, calls=None, input_tokens=10, output_tokens=5):
    return ModelResponse(choices=[{"index": 0, "finish_reason": "tool_calls" if calls else "stop",
        "message": {"role": "assistant", "content": content, "tool_calls": calls}}],
        usage={"prompt_tokens": input_tokens, "completion_tokens": output_tokens,
               "total_tokens": input_tokens + output_tokens})


class ScriptedModel:
    def __init__(self, actions, input_tokens=10, output_tokens=5):
        self.actions = iter(actions)
        self.requests = []
        self.seen = self.requests
        self.options = []
        self.input_tokens, self.output_tokens = input_tokens, output_tokens

    def generate(self, messages, **kwargs):
        self.requests.append(deepcopy(messages))
        self.options.append(deepcopy(kwargs))
        action = next(self.actions)
        action = action() if callable(action) else action
        if isinstance(action, BaseException):
            raise action
        if isinstance(action, ModelResponse):
            return action
        if isinstance(action, str):
            return response(action, input_tokens=self.input_tokens, output_tokens=self.output_tokens)
        name, arguments = action
        if name == "result":
            return response(json.dumps(arguments['answer']), input_tokens=self.input_tokens, output_tokens=self.output_tokens)
        return response(calls=[{"id": f"request-{len(self.requests)}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}],
            input_tokens=self.input_tokens, output_tokens=self.output_tokens)


def as_event_stream(completion):
    """Split a chat.completion JSON body into OpenAI-style server-sent events."""
    base = {key: completion[key] for key in ("id", "created", "model")}
    base["object"] = "chat.completion.chunk"
    events = []
    for choice in completion["choices"]:
        message, index = choice["message"], choice["index"]
        first = {"role": message.get("role", "assistant")}
        if message.get("reasoning_content") is not None:
            first["reasoning_content"] = message["reasoning_content"]
        events.append({**base, "choices": [{"index": index, "delta": first}]})
        if message.get("content") is not None:
            events.append({**base, "choices": [{"index": index, "delta": {"content": message["content"]}}]})
        for position, call in enumerate(message.get("tool_calls") or []):
            events.append({**base, "choices": [{"index": index, "delta": {"tool_calls": [{**call, "index": position}]}}]})
        events.append({**base, "choices": [{"index": index, "delta": {}, "finish_reason": choice["finish_reason"]}]})
    if completion.get("usage") is not None:
        events.append({**base, "choices": [], "usage": completion["usage"]})
    return "".join("data: " + json.dumps(event) + "\n\n" for event in events) + "data: [DONE]\n\n"


def mock_http(monkeypatch, serve):
    """Exercise LiteLLM request construction and response parsing via mock HTTP.

    Successful chat.completion replies are re-sent as an event stream when the
    request asks for streaming, so fixtures exercise the real streaming path.
    """
    import httpx
    def send(client, request, **kwargs):
        reply = serve(request)
        if (reply.status_code == 200 and json.loads(request.content).get("stream")
                and reply.headers.get("content-type", "").startswith("application/json")):
            body = reply.json()
            if body.get("object") == "chat.completion":
                reply = httpx.Response(200, headers={"content-type": "text/event-stream"},
                                       content=as_event_stream(body).encode())
        reply.request = request
        return reply
    monkeypatch.setattr(httpx.Client, 'send', send)
