# RLM two-agent mode

This document explains how memopt's RLM two-agent mode works: what the agents do, which tools they have, how their kernels are checked and timed, how they are sandboxed, and where everything is saved.

## 1. The idea in short

- memopt makes a CUDA kernel faster over several **rounds**.
- Each round, two AI agents work one after the other:
  - **Finder** decides *what to try*: which earlier kernel to start from, and which memory-optimization strategies to apply.
  - **Fixer** *writes the new kernel*.
- A **controller** (plain Python, no AI) then compiles the kernel, checks that it is correct and times it.
- In **RLM mode**, each agent works by writing and running Python code in its own sandboxed Python session (an "RLM agent", for Recursive Language Model). It no longer gets data pasted into its prompt; it fetches and analyzes data in code.
- With RLM mode, Finder can also look at the **entire** Nsight Compute profile of a kernel, not just a 37-metric summary.

## 2. Turning it on

- Install memopt with the RLM extras:
  ```bash
  pip install -e '.[rlm]'
  ```
- Create the agents' own Python environment (only `ipykernel` and `dill`):
  ```bash
  scripts/setup_rlm_kernel.sh        # creates .rlm-kernel/
  ```
- In the run config:
  ```yaml
  method: two_agent
  rlm:
    enabled: true
  ```
- Run as usual, for example:
  ```bash
  memopt optimize --benchmark benchmarks/manifests/memory_gemm.yaml \
                  --config configs/memory_suite_rlm/gemm.yaml --cuda-arch sm_89
  ```
- RLM mode works only with `method: two_agent`. memopt refuses other combinations.
- With `rlm.enabled: false` (the default), memopt behaves exactly as before.

## 3. One round, step by step

1. **Finder starts.** It gets a task message with:
   - the GPU and its limits (shared memory, SM count, peak bandwidth);
   - the kernel's name, interface, sizes and rules;
   - a table of all rounds so far: strategies, which round each was built on, correct or not, time and speedup.
2. **Finder investigates** by running Python: it reads kernels and summaries, profiles rounds and explores the profile data.
3. **Finder answers** by writing `answer.json`, for example:
   ```json
   {"base_round": 4, "strategies": ["Producer-consumer conflicts", "Bank conflicts"]}
   ```
4. **Fixer starts.** Its task message names the round to edit and the chosen strategies, and lists what every earlier round did.
5. **Fixer writes the new kernel** in Python and saves it in `answer.json`:
   ```json
   {"kernel": "<the whole kernel file>", "summary": "<what changed and why>"}
   ```
6. **The controller checks it** (section 7). If a check fails, Fixer gets the error and repairs the kernel, up to 3 times, in the same Python session.
7. **The controller times it** against the original kernel (section 8).
8. **The round is saved**, and the fastest correct round becomes `best/`.

A new Finder and a new Fixer start every round. They know about earlier rounds only through the task message and their tools.

## 4. The agents

### Finder

- **Job:** pick a base round (a correct earlier round) and one or more strategies from the strategy catalog.
- **Sees in its instructions:** the full strategy catalog (each strategy's "profiling signature" and "fix"), how its tools work, and the answer format.
- **Tools:** `read_kernel`, `read_summary`, `profile_kernel` (section 5).
- **Answer rules:** `base_round` must be a correct round, and strategy names must exactly match catalog names, with no repeats.

### Fixer

- **Job:** rewrite the base round's kernel, applying the chosen strategies.
- **Sees in its instructions:** the full strategy catalog, its tool, the rules (keep the interface and kernel name, handle every size, never fake results) and the answer format.
- **Tools:** `read_kernel` only.
- **Has no access to profiling, a compiler or the GPU.** It writes code and the controller tells it whether the code works.
- **Answer rules:** `kernel` is the whole file, and it must differ from the code it was asked to change.

Both agents use the same model, set in `model:` in the config. The recent GEMM run used DeepSeek-V4.1-Flash with high reasoning effort.

## 5. Tools

### The one model tool: `ipython`

- The model has exactly **one** tool, `ipython`. It runs a block of Python code (a "cell") and returns what the code printed.
- The Python session is **persistent**: variables, imports and functions stay between cells.
- For Fixer, the session also survives repairs, so it can reuse its variables after a failed check.
- Long output is cut at about 65,000 characters, so agents should print only what they need.

### Host tools (Python functions inside the session)

These run in memopt itself (outside the sandbox) and are called from a cell with `await`:

| Function | Who | What it returns |
|---|---|---|
| `await read_kernel(round)` | Finder, Fixer | The round's kernel file, as plain text. Failed rounds can be read too. |
| `await read_summary(round)` | Finder | Fixer's summary for that round plus its `results.json`: correctness checks, error, time, speedup. |
| `await profile_kernel(round)` | Finder | The **path** of a JSON file with the round's full Nsight Compute profile (section 6). Only for correct rounds. |

How a host tool call works:
- The function inside the session sends the request over a private socket in the agent's folder.
- memopt checks that the agent is allowed to use that tool, that the arguments fit, and that the call comes from the cell that is running.
- memopt runs the real function and sends the result back.
- Only one host tool runs at a time, so two profiling runs never share the GPU.

### What is not available

- No sub-agents: each agent is one agent.
- No internet, no package installs, no compiler, no GPU, no files outside the agent's own folder (section 9).

## 6. Profiling (`profile_kernel`)

- **When:** only when Finder asks. memopt no longer profiles each new round automatically in RLM mode.
- **How:** memopt runs Nsight Compute on the round's compiled kernel:
  - `ncu --set full --import-source yes`: every section, plus counters per source line;
  - always the same input case, one launch of the main kernel, caches flushed;
  - then it exports the report's raw page, details page and source page (CUDA lines with their SASS).
- **Saved as:** `rounds/<round>/profile/profile.json` (and the raw report and CSVs next to it).
- **Given to Finder:** a copy at `profiles/round_NN.json` in Finder's folder. The tool returns only this path, and Finder loads it with `json.load(open(path))`.
- **Asked twice for the same round:** memopt returns the saved file without profiling again.

What is in `profile.json`:

| Key | Contents |
|---|---|
| `metrics` | Every collected metric, about 1,700: `{name: {"value", "unit"}}`. Throughput, DRAM and cache traffic, sectors and requests, bank conflicts, stall reasons, occupancy, launch and device attributes. |
| `sections` | Nsight Compute's summary values by section, about 85: Speed Of Light, Memory Workload Analysis, Occupancy, Launch Statistics, Warp State Statistics, Source Counters, … |
| `rules` | Nsight Compute's own findings, for example "UncoalescedGlobalAccess", with a description and estimated speedup. |
| `source` | One entry per CUDA source line: its code, its counters, and its SASS instructions with their own counters (warp stalls by reason, instructions executed, access size, L2 sectors). Counters that are zero are left out. |

Not included: Nsight Compute's sampling timelines and charts, which can't be exported as CSV. They stay in `ncu_full.ncu-rep`.

Round 0 still gets the old 37-metric summary as well (`summary.json`), because the GPU details in the task message come from it.

## 7. How a kernel is checked

The controller stops at the first failure:

1. The main kernel still has its original name.
2. It compiles.
3. Its output matches the original kernel's on the test inputs.
4. Its output also matches on new random inputs.
5. `compute-sanitizer` finds no memory errors.

- If a check fails, Fixer gets the error message (not the failing inputs) and repairs the kernel. It gets up to 3 repairs.
- A round whose kernel never passes is saved as failed and can't be used as a base round.

## 8. How a kernel is timed

- The **original kernel is timed again every round**, right before the new kernel.
- **Each kernel:** 2 warm-up runs (not counted), then 20 timed runs measured with CUDA events.
- From the 20 runs: **median, min and max** are saved in `results.json`.
- **Speedup = original's median ÷ new kernel's median.** If a benchmark has several input cases, their speedups are combined with a geometric mean.
- Settings: `timing: {warmups: 2, batches: 1, samples_per_batch: 20}`. Runs before 2026-11-27 used 10 warm-ups and 5 batches of 20.
- Known issue: on this machine the original GEMM kernel switches between about 2.55 ms and 3.67 ms, so its speedups move by about ±10% even when the new kernel's time doesn't change. Min and max show when this happens.

## 9. The sandbox

Each agent's Python session runs in a sandbox built with **Landlock** and **seccomp**, two Linux kernel features that need no admin rights.

| | Allowed | Blocked |
|---|---|---|
| Read and run | system programs and libraries, the agent's Python (`.rlm-kernel`) and its standard library | |
| Read only | SSL certificates, time zones, locales, a few `/etc` files, `/dev/urandom` | `/etc/passwd`, `/home`, `/proc`, the repo, `.env`, other runs, `.venv` (where nvcc and ncu live) |
| Write | the agent's own folder (`internal/rounds/round_NN/<role>_workspace/`) and `/dev/null` | everything else, including host `/tmp` |
| Network | Unix sockets in its folder (for host tools) | TCP, UDP and raw IP: no internet and no localhost |
| Environment | `HOME`, `PATH`, `TMPDIR` and a few Python settings | every host variable, including API keys |
| Processes | its own child processes | signalling memopt or other host processes |

- The limits are applied before any agent code runs. They can't be removed and apply to every program the agent starts.
- If the sandbox can't be set up, the session doesn't start.
- Unlike Docker, Landlock doesn't hide that host files exist: the agent can tell a path exists but can't read, list or change it.
- The sandbox code is in `src/RLM_Agent_Core/landlock_exec.py` and `sandbox.py`.

## 10. Answers, limits and feedback

### `answer.json`

- Each agent finishes by writing `answer.json` in its folder and replying with a short confirmation.
- The file must match a JSON Schema, which is also shown in the agent's instructions:
  - Finder: `base_round` must be one of the correct rounds; `strategies` must be 1+ unique catalog names.
  - Fixer: `kernel` and `summary` must be non-empty strings (kernel up to 200,000 characters).
- If the file is missing or doesn't match, the runtime tells the agent what's wrong and it tries again.
- After that, the controller runs its own checks (for example "the kernel is identical to the code you were asked to change"). If they fail, the agent gets the reason and can correct `answer.json`, up to 3 times.

### Limits

- **Turns:** `agent_steps.finder` / `agent_steps.fixer` (default 50) is the hard limit on model replies per call. Fixer gets a fresh 50 for each repair.
- **Finish-up:** at 80% of the turns (40 of 50), the agent is told to finish, and its host tools stop working.
- **Long replies:** if a reply is cut off at the token limit, the agent is asked to continue, up to 3 times.
- **Long conversations:** near `rlm.context_window` (default 128,000 tokens), older turns are summarized.
- **Cell time:** one cell can run for `timeouts.profile` + 120 seconds, so a cell that profiles can wait for Nsight Compute.
- **Budget:** every model call goes through memopt's budget (`limits.max_cost_usd`, `max_llm_calls`, `max_wall_minutes`), with memopt's retries and provider settings. The run stops cleanly when a budget runs out.
- **Budget line:** after every cell, the agent sees a line like `[runtime budget: this is assistant turn 3/40]`.

## 11. Files saved by a run

```text
runs/<run>/
├── rounds/round_NN_<strategies>/
│   ├── kernel/kernel.cuh        the round's kernel
│   ├── summary.md               Fixer's summary
│   ├── results.json             checks, times (median/min/max), speedup, attempts
│   └── profile/                 only if Finder profiled this round
│       ├── profile.json         the full profile Finder read
│       └── ncu_full.ncu-rep     the Nsight Compute report (open in Nsight Compute)
├── best/                        fastest correct kernel and its diff
└── internal/rounds/round_NN/
    ├── finder_trace.json        Finder's conversation (shown on the website)
    ├── fixer_trace.json         Fixer's conversation
    ├── finder_workspace/        Finder's sandbox folder: answer.json, profiles/, event log
    ├── fixer_workspace/         Fixer's sandbox folder
    ├── *_answer.schema.json     the answer schemas (outside the sandbox)
    ├── *_prompts/               the exact instructions each agent got
    └── attempt-N/               each submitted kernel's source, build and check results
```

## 12. Viewing a run

```bash
memopt serve --runs runs --port 8765
# open http://127.0.0.1:8765 (from another computer: ssh -L 8765:127.0.0.1:8765 <host>)
```

For RLM runs the website shows:
- "FINDER → FIXER · RLM" in the run header;
- every Python cell the agents ran, with its output;
- repair requests and controller/runtime feedback as separate cards;
- for profiled rounds, Nsight Compute's rule findings and section values (the full JSON is under Artifacts);
- for correct rounds Finder never profiled: "Not profiled".

## 13. Settings

| Setting | Default | Meaning |
|---|---|---|
| `rlm.enabled` | `false` | `true` turns on RLM mode (two_agent only) |
| `rlm.kernel_python` | `.rlm-kernel/bin/python` | Python for the agents' sessions; must be a separate venv |
| `rlm.context_window` | `128000` | when older turns get summarized |
| `agent_steps.finder` / `.fixer` | `50` / `50` | model replies per call |
| `limits.max_rounds` / `.max_repairs` | `5` / `3` | rounds after round 0; repairs per round |
| `mode` | `profiler_guided` | `source_only` removes `profile_kernel` |
| `timeouts.profile` | `180` | seconds for one Nsight Compute run (the GEMM config uses 600) |
| `timing` | `2` / `1` / `20` | warm-ups / batches / timed runs |

## 14. Where the code is

| File | What it does |
|---|---|
| `src/memopt/rlm.py` | builds Finder and Fixer as RLM agents: tools, answer schemas, model adapter, traces |
| `src/memopt/loop.py` | the round loop; switches to RLM agents when `rlm.enabled` |
| `src/memopt/profiling.py` | `collect_full` and the parser that builds `profile.json` |
| `src/memopt/memopt_prompts/finder/*_rlm.md`, `fixer/*_rlm.md` | the agents' instructions and task wording |
| `src/RLM_Agent_Core/` | the RLM agent runtime: model loop, Python session, tool broker, answer checks, context summarizing |
| `src/RLM_Agent_Core/landlock_exec.py`, `sandbox.py` | the sandbox |
| `tests/test_rlm_loop.py`, `tests/test_rlm_sandbox.py` | tests for the RLM rounds and the sandbox |

## 15. Limits and known issues

- **Cost:** about 2× the non-RLM mode on GEMM ($0.73 vs $0.34 for 10 rounds), because agents take many short turns and each turn resends the whole conversation.
- **Two changes at once:** RLM mode changes how the agents work *and* gives Finder the full profile, so a result difference can't be put down to one of them alone.
- **One run so far:** the GEMM comparison is one run against one run.
- **Unstable baseline on GEMM:** see section 8.
- **Sandbox limits:** host process names and file names are visible (contents are not); read-only network-interface information is allowed because the messaging library the session uses (ZeroMQ) needs it.
- **Only two-agent mode:** single-agent mode can't use RLM agents yet.
