# RLM Agent Core

`RLM_Agent_Core` runs one model-driven agent with a persistent IPython kernel. The model receives
one provider-level tool named `ipython`. Code executed in that kernel can use approved host tools
through the tool broker.

This package runs one agent. It does not decide workflow stage order, create controllers, or pass
one stage's output to another stage. Those responsibilities belong to the calling harness.

## What is required

Before running the core, provide:

1. A LiteLLM provider model and its API key.
2. An existing workspace directory where the agent can write files.
3. A Draft 2020-12 JSON Schema for the final `answer.json`.
4. The packaged runtime prompt directory.
5. A Python environment containing `ipykernel`, `dill` and any packages the agent needs.
6. Linux with Landlock enabled (kernel 5.13 or newer; `landlock` listed in
   `/sys/kernel/security/lsm`). No root, Docker or Bubblewrap is needed.

A small, separate kernel environment keeps the agent away from host tools that live in the main
environment (for example compilers or profilers installed into it):

```bash
python3 -m venv kernel-env
kernel-env/bin/pip install ipykernel dill
```

The examples below set `runtime.kernel_python` directly. You may instead set
`RLM_KERNEL_PYTHON` to the kernel environment's `bin/python`.

Set the API key expected by the selected LiteLLM provider. For example:

```bash
export OPENAI_API_KEY="..."
```

## 1. Create the answer schema

The final answer is not taken only from the model's text. The agent must write `answer.json` in the
workspace, and that file must match the configured schema.

Example `answer.schema.json`:

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "additionalProperties": false,
  "required": ["answer"],
  "properties": {
    "answer": {
      "type": "string"
    }
  }
}
```

The schema must be self-contained. External JSON Schema references are not allowed.

## 2. Create the TOML configuration

Paths in the TOML file may be absolute or relative to the TOML file. `load_config()` is strict: it
rejects unknown sections, unknown fields, missing required fields, and values with the wrong type.

Example `rlm.toml`:

```toml
[identity]
run_id = "example-run"
agent_id = "example-agent"
role = "orchestrator"

[model]
# Use the complete LiteLLM model route.
provider_model = "openai/gpt-5"
reasoning_effort = "high"
context_window = 128000
reserve_tokens = 16384
max_output_tokens = 8192
request_timeout_seconds = 120
# temperature = 0.2

[runtime]
workspace = "./workspace"
answer_schema = "./answer.schema.json"
prompt_directory = "./src/RLM_Agent_Core/runtime_prompts"
sandbox = "constrained"
kernel_python = "./kernel-env/bin/python"
tool_concurrency = 8

[kernel]
cell_timeout_seconds = 300
interrupt_grace_seconds = 10
checkpoint_timeout_seconds = 30
checkpoint_keep_last = 3
max_recovery_cycles = 2
start_timeout_seconds = 30
shutdown_grace_seconds = 5
max_output_chars = 65536

[limits]
soft_turn_limit = 150
hard_turn_limit = 200
output_continuation_attempts = 3
soft_cost_limit_usd = 150.0
show_cost_in_budget_suffix = true

[compaction]
keep_recent_tokens = 20000
summary_max_tokens = 6000
tool_result_preview_chars = 12000
compaction_summary_attempts = 2
compaction_recursive_attempts = 5
total_compaction_attempts = 20
```

Create the workspace before starting the agent:

```bash
mkdir -p workspace
```

When using an installed wheel, find its packaged prompts with:

```bash
python -c 'from pathlib import Path; import RLM_Agent_Core; print(Path(RLM_Agent_Core.__file__).parent / "runtime_prompts")'
```

Use the printed path as `runtime.prompt_directory`.

## 3. Run the agent from Python

```python
from RLM_Agent_Core import RLMCore, load_config


config = load_config("rlm.toml")

with RLMCore(config) as agent:
    result = agent.run(
        [
            {
                "role": "user",
                "content": "Complete the task and write the final answer.json.",
            }
        ]
    )

if not result.ok:
    raise RuntimeError(result.error or f"Agent stopped: {result.stop_reason}")

print(result.answer)
print(result.answer_path)
print(result.report)
```

Do not include a `system` message in `agent.run(...)`. The system prompt is loaded from
`runtime_prompts/system.txt`, combined with the configured answer schema, and managed by the core.

The context manager always shuts down the kernel and tool broker. Use it for normal Python calls.

## Override the system prompt

`agent.run()` does not accept a `system` message. To use a different system prompt, copy the
complete runtime prompt bundle, edit its `system.txt`, and configure the copied directory.

From the repository root:

```bash
cp -R src/RLM_Agent_Core/runtime_prompts my_rlm_prompts
```

Edit `my_rlm_prompts/system.txt`. It must contain the `{{answer_schema}}` placeholder because the
core replaces that placeholder with the configured JSON Schema when the agent starts. Do not add
other `{{...}}` variables because the standalone core supplies only `answer_schema`.

Minimal custom `system.txt`:

```text
You are an agent. Use the IPython tool to complete the user's task.

Your authoritative final output is answer.json in the workspace root. Write strict JSON that
matches the schema below. After writing the file, respond with a short completion message.

# Final answer JSON Schema

<answer_schema>
{{answer_schema}}
</answer_schema>
```

Point the configuration at the copied directory:

```toml
[runtime]
workspace = "./workspace"
answer_schema = "./answer.schema.json"
prompt_directory = "./my_rlm_prompts"
sandbox = "constrained"
kernel_python = "./kernel-env/bin/python"
tool_concurrency = 8
```

Keep the other files inside `my_rlm_prompts`. They contain the kernel, validation, budget,
compaction, and broker messages required by the core. `RLMCore` validates the complete prompt
bundle during startup and fails immediately if a required file is missing or empty.

The chosen `system.txt` normally remains fixed for that agent run. The higher-level harness can
intentionally replace it through the core's turn-boundary callbacks, for example after continual
refinement updates the agent instructions.

## Important result fields

`RLMCore.run()` returns an `AgentResult` containing:

| Field | Meaning |
|---|---|
| `ok` | `True` only when a valid `answer.json` was produced and no runtime error occurred. |
| `answer` | The parsed JSON value from the validated `answer.json`. |
| `answer_path` | The final answer file path when validation succeeds. |
| `final_text` | The model's short final response after writing the answer file. |
| `turns` | Number of completed provider calls. |
| `stop_reason` | Why the agent stopped, such as `completed`, `failed`, or `hard_turn_limit`. |
| `error` | The runtime or provider error when the run fails. |
| `messages` | Complete in-memory conversation history for this agent run. |
| `report` | Execution statistics for turns, cost, tools, validation, compaction, and recovery. |

## Files written by a run

For `run_id = "example-run"` and `agent_id = "example-agent"`, the main files are:

```text
workspace/
├── answer.json
├── attempt_artifacts/
│   └── example-run/
│       └── example-agent/
│           ├── events.jsonl
│           ├── report.json
│           ├── final.txt
│           └── checkpoints/
└── .rlm_runtime/
    └── example-run/
        └── example-agent/
```

`partial_output.txt` may be written instead of `final.txt` when a truncated model response cannot
be completed. Runtime socket and kernel files live below `.rlm_runtime`.

## Configuration sections

### `[identity]`

| Field | Meaning |
|---|---|
| `run_id` | Groups artifacts belonging to the same run. |
| `agent_id` | Identifies this agent within the run. |
| `role` | Controls which registered host tools this agent may call. |

All three fields are required and cannot be empty.

### `[model]`

| Field | Meaning |
|---|---|
| `provider_model` | Exact LiteLLM provider/model route, such as `baseten/...` or `fireworks_ai/...`. |
| `context_window` | Total context size used by the compaction calculator. |
| `reasoning_effort` | One of `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max`; the provider must support it. |
| `reserve_tokens` | Context reserved for model output and provider overhead. |
| `max_output_tokens` | Optional maximum tokens requested for one model response. |
| `request_timeout_seconds` | Timeout for one provider attempt; `0` uses the remaining retry deadline. |
| `temperature` | Optional non-negative sampling temperature. |

`provider_model`, `context_window`, and `reasoning_effort` are required. Retryable failures use
exponential backoff with jitter. Each model call has one hard five-minute request-and-wait deadline.

### `[runtime]`

| Field | Meaning |
|---|---|
| `workspace` | Existing directory visible and writable inside the kernel sandbox. |
| `answer_schema` | Draft 2020-12 schema used to validate `workspace/answer.json`. |
| `prompt_directory` | Directory containing the packaged RLM runtime prompts. |
| `sandbox` | Optional; `constrained` (the default) is the only accepted value: a Landlock-confined filesystem and no kernel networking (see [Sandbox](#sandbox)). |
| `kernel_python` | Python interpreter used to launch the isolated IPython kernel. |
| `tool_concurrency` | Maximum number of simultaneous brokered host-tool calls. |

`workspace`, `answer_schema`, and `prompt_directory` are required in TOML. An empty
`kernel_python` value uses `RLM_KERNEL_PYTHON`, then the current Python interpreter.

### `[kernel]`

| Field | Meaning |
|---|---|
| `cell_timeout_seconds` | Maximum normal agent-cell execution time. |
| `interrupt_grace_seconds` | Time allowed for a timed-out kernel to respond to interruption. |
| `checkpoint_timeout_seconds` | Maximum time allowed to create or restore a kernel checkpoint. |
| `checkpoint_keep_last` | Number of recent kernel-variable checkpoints retained. |
| `max_recovery_cycles` | Maximum kernel restart cycles before the run fails. |
| `start_timeout_seconds` | Maximum time allowed for kernel startup. |
| `shutdown_grace_seconds` | Time allowed for clean shutdown before forced termination. |
| `max_output_chars` | Maximum cell-output characters returned to the model. |

All kernel values must be greater than zero.

### `[limits]`

| Field | Meaning |
|---|---|
| `soft_turn_limit` | At this turn, disable host tools and ask the agent to finish; `0` disables it. |
| `hard_turn_limit` | Stop the agent at this turn; `0` disables it. |
| `output_continuation_attempts` | Continuations after truncated output; `-1` is unlimited and `0` disables continuation. |
| `soft_cost_limit_usd` | Ask the agent to finish at this known cost; `-1` or `0` disables the limit. |
| `show_cost_in_budget_suffix` | Show known model cost in tool-result budget messages. |

When both turn limits are enabled, `soft_turn_limit` must be smaller than `hard_turn_limit`.

### `[compaction]`

| Field | Meaning |
|---|---|
| `keep_recent_tokens` | Approximate recent conversation tokens preserved during compaction. |
| `summary_max_tokens` | Maximum output tokens requested from the summary model call. |
| `tool_result_preview_chars` | Maximum tool-result characters retained in compacted context. |
| `compaction_summary_attempts` | Summary attempts per pass. |
| `compaction_recursive_attempts` | Additional passes allowed when the request still does not fit. |
| `total_compaction_attempts` | Total compaction passes allowed across the agent run. |

The three sizes must be positive. Attempt settings use `-1` for unlimited, `0` for disabled, and a
positive integer for an exact maximum.

## Sandbox

Every kernel starts through `landlock_exec.py`, which confines its own process and then execs
`ipykernel`. The limits are applied before any agent code runs, cannot be loosened afterwards,
and are inherited by every process the agent starts. If they cannot be applied, the kernel does
not start.

There is one sandbox profile, `constrained`, and it is always on:

| Resource | Access |
|---|---|
| Read and execute | `/bin`, `/usr/bin`, `/lib`, `/lib64`, `/usr/lib`, `/usr/lib64`, the kernel environment, the interpreter and its standard library |
| Read only | CA certificates, `/etc/hosts`, `/etc/resolv.conf`, `/etc/nsswitch.conf`, `/etc/ld.so.cache`, time zones, locales, `/dev/random`, `/dev/urandom`, `/dev/zero` |
| Read and write | the workspace and `/dev/null` |
| Everything else | denied, including `/home`, `/proc`, `/etc/passwd` and host `/tmp` |
| Environment | cleared; only `HOME`, `PATH`, `VIRTUAL_ENV`, `TMPDIR`, locale and Python flags are set |
| Signals and abstract Unix sockets | limited to the sandbox (Landlock ABI 6 or newer) |
| Network | none: only Unix and route-netlink sockets can be created (seccomp), so TCP, UDP and raw IP fail; TCP bind and connect are also denied by Landlock (ABI 4 or newer); io_uring is disabled |

Host tools that need the network run on the host through the tool broker.

`TMPDIR` points at `.rlm_runtime/tmp` in the workspace, so `tempfile` works. Code that writes to a
literal `/tmp/...` path fails. The tool broker and Jupyter sockets are Unix sockets inside the
workspace, which is why the kernel needs no network at all.

Unlike a container, Landlock does not hide host processes or file names: the agent can tell that
a path exists, but cannot read, list or change it, and cannot signal processes outside the
sandbox. Route netlink is allowed because ZeroMQ needs `getifaddrs()`; it reveals the host's
interface addresses but cannot send traffic.

## Optional host tools

Without a registry, the model can still call the provider-level `ipython` tool, but no additional
host functions are exposed inside the kernel. Register trusted host functions when needed:

```python
from RLM_Agent_Core import RLMCore, load_config
from RLM_Agent_Core.tools import RunContext, ToolRegistry, ToolSpec


def lookup_record(record_id: str) -> dict[str, str]:
    return {"record_id": record_id, "status": "found"}


config = load_config("rlm.toml")
registry = ToolRegistry()
registry.register(
    ToolSpec(
        name="lookup_record",
        handler=lookup_record,
        description="Look up one record by its identifier.",
        roles=frozenset({config.role}),
    )
)

with RLMCore(
    config,
    registry=registry,
    run_context=RunContext(role=config.role),
) as agent:
    result = agent.run([{"role": "user", "content": "Look up record ABC and answer."}])
```

The model can then execute this inside IPython:

```python
record = await lookup_record("ABC")
```

The broker validates the agent role, arguments, active cell, and concurrency before returning a
result to the kernel. Tool handlers run in the trusted host process, not inside the sandbox.

## Python files

| File | Purpose |
|---|---|
| `__init__.py` | Exposes the small public Python API, including `RLMCore`, `RLMConfig`, and `load_config`. |
| `answer.py` | Loads the answer schema and strictly validates the workspace's final `answer.json`. |
| `compaction.py` | Estimates request size and summarizes older conversation content when context becomes too large. |
| `config.py` | Defines, loads, resolves, and validates the standalone RLM configuration. |
| `core.py` | Runs the main model, IPython, tool-call, validation, recovery, and completion loop for one agent. |
| `cost_budget.py` | Tracks known model cost and triggers soft cost-based finalization. |
| `events.py` | Writes sanitized, ordered execution events to `events.jsonl`. |
| `execution_stats.py` | Converts detailed execution events into the smaller `report.json` statistics summary. |
| `kernel.py` | Starts and controls the persistent sandboxed IPython kernel and executes cells in order. |
| `kernel_checkpoints.py` | Saves and restores serializable kernel variables after kernel failure. |
| `model.py` | Calls LiteLLM, normalizes provider responses, and retries temporary failures within five minutes. |
| `prompts.py` | Loads and strictly renders packaged prompt files. |
| `sandbox.py` | Selects the kernel interpreter and builds the Landlock policy and kernel command. |
| `landlock_exec.py` | Applies Landlock and seccomp to its own process, then execs the kernel. |
| `tool_broker.py` | Connects approved kernel tool calls to trusted host-side tool handlers through a private socket. |
| `tools.py` | Defines the host-tool registry, tool permissions, argument binding, and run context. |
