"""Task messages for Finder and Fixer, rendered as short Markdown.

Agents get the hardware, the kernel they must not break, and the rounds so
far. Everything else (code, profiles, summaries) is read through tools. Build
commands, timing rules, tolerances, host paths and hashes stay out: the
controller enforces them by testing.
"""
from __future__ import annotations

import json

ERROR_CHARS = 600
SUMMARY_CHARS = 2000

# Device attributes NCU reports with every profile, under readable names.
DEVICE_ATTRIBUTES = {
    "device__attribute_display_name": "name",
    "device__attribute_multiprocessor_count": "sm_count",
    "device__attribute_l2_cache_size": "l2_cache_bytes",
    "device__attribute_max_shared_memory_per_multiprocessor": "shared_memory_per_sm_bytes",
    "device__attribute_max_shared_memory_per_block": "shared_memory_per_block_bytes",
    "device__attribute_max_shared_memory_per_block_optin": "shared_memory_per_block_optin_bytes",
    "device__attribute_max_registers_per_multiprocessor": "registers_per_sm",
    "device__attribute_max_registers_per_thread": "registers_per_thread_max",
    "device__attribute_max_threads_per_block": "threads_per_block_max",
    "device__attribute_max_threads_per_multiprocessor": "threads_per_sm_max",
    "device__attribute_max_blocks_per_multiprocessor": "blocks_per_sm_max",
    "device__attribute_warp_size": "warp_size",
    "device__attribute_clock_rate": "sm_clock_khz",
    "device__attribute_memory_clock_rate": "memory_clock_khz",
    "device__attribute_global_memory_bus_width": "memory_bus_width_bits",
}

# Contract fields that describe what the kernel must keep doing. Build, timing,
# cache and checking details are the controller's business.
KERNEL_FIELDS = ("interface", "semantics", "dtype", "supported_sizes", "coefficients", "restrictions")


def _clip(text, limit):
    text = str(text).strip()
    return text if len(text) <= limit else text[:limit] + " [truncated]"


def _integral(value):
    return int(value) if isinstance(value, float) and value.is_integer() else value


def hardware(environment: dict, device: dict | None, config: dict) -> str:
    device = dict(device or {})
    gpus = environment.get("gpus") or []
    name = device.pop("name", None) or (gpus[0].get("name") if gpus else None) or "unknown GPU"
    lines = ["# Hardware", "", f"- GPU: {name}"]
    if gpus and gpus[0].get("compute_capability"):
        lines.append(f"- Compute capability: {gpus[0]['compute_capability']}")
    lines.append(f"- Compile target: {config.get('cuda_arch')}")
    width, clock = device.get("memory_bus_width_bits"), device.get("memory_clock_khz")
    if isinstance(width, (int, float)) and isinstance(clock, (int, float)):
        # NCU reports the memory clock; data moves on both clock edges.
        lines.append(f"- Approximate peak DRAM bandwidth: {round(width / 8 * clock * 1e3 * 2 / 1e9)} GB/s")
    for key, value in device.items():
        lines.append(f"- {key}: {_integral(value)}")
    return "\n".join(lines)


def kernel(spec: dict) -> str:
    lines = ["# Kernel to optimize", "", f"- Benchmark: {spec['id']}"]
    if spec.get("description"):
        lines.append(f"- Description: {spec['description']}")
    lines.append(f"- Main kernel name: `{spec['kernel_name']}` (keep it literally; profiling selects the kernel by name)")
    contract = spec.get("contract") or {}
    for field in KERNEL_FIELDS:
        if contract.get(field):
            lines.append(f"- {field.replace('_', ' ').capitalize()}: {contract[field]}")
    lines.append("- Never hard-code outputs, skip work, modify inputs or launch outside the supplied stream.")
    return "\n".join(lines)


def _speedup(entry: dict) -> str:
    value = entry.get("speedup_vs_baseline")
    return f"{value:.3f}x" if isinstance(value, (int, float)) else "-"


def _time(entry: dict) -> str:
    value = entry.get("ms")
    return f"{value:.4g}" if isinstance(value, (int, float)) else "-"


def _built_on(entry: dict) -> str:
    return "-" if entry.get("base_round") is None else str(entry["base_round"])


def rounds_table(rounds: list[dict], best: int) -> str:
    lines = ["| Round | Name | Strategies | Built on | Correct | Time (ms) | Speedup vs baseline |",
             "|---|---|---|---|---|---|---|"]
    for entry in rounds:
        mark = " (fastest)" if entry["round"] == best else ""
        strategies = ", ".join(entry.get("strategies") or []) or "-"
        lines.append(f"| {entry['round']} | {entry['name']}{mark} | {strategies} | {_built_on(entry)} | "
                     f"{'yes' if entry.get('correct') else 'no'} | {_time(entry)} | {_speedup(entry)} |")
    shaped = [entry for entry in rounds if entry.get("cases")]
    if shaped:
        names = list(shaped[0]["cases"])
        lines += ["", "The speedup above is the geometric mean over the timed cases and the time is the first case's. "
                  "Each case, as time in ms (speedup vs baseline):", "",
                  "| Round | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for entry in shaped:
            cells = [f"{entry['cases'][name]['ms']:.4g} ({entry['cases'][name]['speedup_vs_baseline']:.3f}x)"
                     if name in entry["cases"] else "-" for name in names]
            lines.append(f"| {entry['round']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def finder_message(state: dict, environment: dict, device: dict | None) -> str:
    config, spec = state["config"], state["spec"]
    profiled = config["mode"] == "profiler_guided"
    number = state["round"] + 1
    lines = [hardware(environment, device, config), "", kernel(spec), "",
             f"# Rounds so far (this is round {number} of {config['limits']['max_rounds']})", "",
             rounds_table(state["rounds"], state["best"]), "",
             "Round 0 is the original kernel. Speedups are measured directly against it.",
             ("Every correct round has a profile you can read." if profiled else
              "This run is source-only: there are no profiles, so selections are hypotheses."),
             "Use `base_round` to choose which correct round's kernel Fixer edits."]
    return "\n".join(lines)


def _round_notes(entry: dict) -> list[str]:
    status = f"correct, {_speedup(entry)} vs baseline" if entry.get("correct") else "failed"
    strategies = ", ".join(entry.get("strategies") or []) or "-"
    lines = [f"## Round {entry['round']}: {entry['name']}", "",
             f"- Strategies: {strategies}", f"- Built on: round {_built_on(entry)}", f"- Result: {status}"]
    if entry.get("error"):
        lines.append(f"- Last error: {_clip(entry['error'], ERROR_CHARS)}")
    lines += ["", _clip(entry.get("summary") or "(no summary)", SUMMARY_CHARS), ""]
    return lines


def finder_outcome_message(state: dict, attempt_errors: list[str]) -> str:
    """What a Finder that lives across rounds is told after each round: the result of the round it planned."""
    config, rounds = state["config"], state["rounds"]
    entry = rounds[-1]
    number = state["round"] + 1
    status = (f"correct, {_time(entry)} ms, {_speedup(entry)} vs baseline" if entry.get("correct")
              else f"failed after {entry.get('attempts', 0)} submissions")
    lines = [f"# Result of round {entry['round']}", "",
             f"- Built on: round {_built_on(entry)}",
             f"- Strategies: {', '.join(entry.get('strategies') or []) or '-'}",
             f"- Result: {status}",
             f"- Fixer submissions: {entry.get('attempts', 0)}", ""]
    for index, error in enumerate(attempt_errors, 1):
        lines += [f"## Failed submission {index}", "", "```text", _clip(error, 1500), "```", ""]
    lines += ["## Fixer's summary", "", _clip(entry.get("summary") or "(no summary)", SUMMARY_CHARS), "",
              f"# Rounds so far (this is round {number} of {config['limits']['max_rounds']})", "",
              rounds_table(rounds, state["best"]), "",
              "Choose the next experiment: the round to build on, the strategies, and your instructions for the "
              "new Fixer. Finish by writing answer.json again and replying with a short confirmation."]
    return "\n".join(lines)


def fixer_message(state: dict, environment: dict, device: dict | None,
                  base_round: int, strategies: list[str], instructions: str | None = None) -> str:
    config = state["config"]
    lines = [hardware(environment, device, config), "", kernel(state["spec"]), "",
             "# This round", "", f"- Edit the kernel of round {base_round}.",
             f"- Apply these strategies, in priority order: {', '.join(strategies)}.", ""]
    if instructions is not None:
        lines += ["## Finder's instructions", "", instructions.strip(), ""]
    lines += ["# Previous rounds", ""]
    for entry in state["rounds"]:
        lines += _round_notes(entry)
    return "\n".join(lines).rstrip()


def single_agent_message(state: dict, environment: dict, device: dict | None, code: str,
                         profile: dict | None, attempts_per_round: int) -> str:
    """The one task message of a single-agent conversation (also used to resume)."""
    config = state["config"]
    rounds, best = state["rounds"], state["best"]
    entry = rounds[best]
    lines = [hardware(environment, device, config), "", kernel(state["spec"]), "",
             f"# Rounds so far ({state['round']} of {config['limits']['max_rounds']} optimization rounds finished)", "",
             rounds_table(rounds, best), "",
             "Round 0 is the original kernel. Speedups are measured directly against it.",
             f"Each round allows {attempts_per_round} submissions in a row before it closes as failed.", ""]
    if len(rounds) > 1:
        lines += ["# Previous rounds", ""]
        for previous in rounds[1:]:
            lines += _round_notes(previous)
    lines += [f"# Starting kernel: round {best} ({entry['name']})", "", "```cuda", code.rstrip(), "```", ""]
    if profile is not None:
        lines += [f"# Profile of round {best}", "", "```json", json.dumps(profile, indent=1), "```"]
    elif config["mode"] != "profiler_guided":
        lines.append("This run is source-only: submissions are not profiled.")
    return "\n".join(lines).rstrip()


def repair_message(error: str, attempt: int, remaining: int) -> str:
    return "\n".join([f"# Attempt {attempt} failed", "",
                      f"Repairs left after this one: {remaining}.", "", "```text", _clip(error, 8000), "```"])
