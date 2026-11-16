# Finder, Fixer and single-agent prompts

| Role | System instructions | Task | Repair follow-up |
|---|---|---|---|
| Finder | `finder/system.md` | `finder/input.md` | none; invalid answers get validation feedback |
| Fixer | `fixer/system.md` | `fixer/input.md` | `fixer/repair_input.md` |
| Single agent (`method: single_agent`) | `single_agent/system.md`, or `single_agent/system_no_catalog.md` with `strategy_guidance.show_catalog: false` | `single_agent/input.md` | none; each `submit_kernel` result carries the error or the profile |

`system.md` is sent as the system message. Both end with a `{{strategy_catalog}}` placeholder that the controller replaces with the run's strategy catalog: one `## <name>` section per strategy, with its profiling signature and fix.

The user message is the role's `input.md` followed by a short Markdown task message built in `context.py`:

- **Both agents:** hardware (GPU, compute capability, bandwidth and NCU device limits when profiled) and the kernel to optimize. The kernel part covers its literal name, interface, semantics, dtype, sizes and rules. Build commands, timing rules and tolerances are left out because the controller enforces them.
- **Finder:** a table of finished rounds with strategies, the round each was built on, correct yes/no, time and speedup vs round 0. The fastest round is marked.
- **Fixer:** the round to edit, the selected strategies, and every earlier round's strategies, result and summary.

Tools take a round number, where 0 is the original kernel:

| Tool | Finder | Fixer |
|---|---|---|
| `read_kernel(round)` | ✓ | ✓ |
| `read_profile(round)` | ✓ (profiled runs) | |
| `read_summary(round)` | ✓ | |

Final answers are a single JSON object:

- **Finder:** `{"base_round": 1, "strategies": ["Uncoalesced access"]}`. The base must be a correct round, and the names must be unique, exact catalog keys.
- **Fixer:** `{"kernel": "<whole kernel.cuh>", "summary": "..."}`. The kernel must differ from the code it was asked to change.

The controller checks each answer's format and returns the problem as feedback, so the agent can answer again within its step limit. A format error is not a repair.

After Fixer answers, the controller writes the kernel into a copy of the original source and runs these checks in order:

1. kernel-name check;
2. build;
3. correctness cases;
4. held-out inputs;
5. compute-sanitizer.

On a failure it sends `repair_input.md` with the error in the same conversation, up to `limits.max_repairs` times.

The prompt set is copied to `internal/prompts/` when a run starts, and resumed runs use that copy.

## Provenance

These templates adapt the CudaForge Judge/Coder/error-feedback approach (`third_party/CudaForge/prompts/judger_optimization.py`, `optimization.py` and `error.py`, at commit `eaba693fa01bdafc9848334cada2d789e240ce3f`). [LICENSE](LICENSE) preserves CudaForge's MIT notice. No prompt quality or speedup claim is implied.

## Single agent

The single agent has one conversation for the whole run. Its task message (`context.single_agent_message`) contains:
- the hardware and the kernel to optimize, as above;
- the rounds table and the summaries of earlier rounds;
- the fastest correct kernel so far and its profile.

Its only tool is `submit_kernel(kernel, summary, strategies)`. The controller checks each submission. A correct kernel becomes a round and the result includes its profile; a failure returns the error. A round closes as failed after `1 + limits.max_repairs` failures in a row, and the controller ends the run after the last round.
