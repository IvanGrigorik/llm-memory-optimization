"""Summarize one agent's execution events."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .config import LimitsConfig


def build_execution_stats(
    events: list[dict[str, Any]],
    *,
    stop_reason: str,
    turns: int,
    limits: LimitsConfig,
    cost_budget: dict[str, Any],
    answer_contract: dict[str, Any],
) -> dict[str, Any]:
    # Build a small summary from the detailed event log.
    counts = Counter(str(event.get("event")) for event in events)
    usage = Counter()
    for event in events:
        if event.get("event") != "model_completed":
            continue
        for key, value in (event.get("usage") or {}).items():
            if isinstance(value, (int, float)):
                usage[key] += value
    compaction_passes_started = [event for event in events if event.get("event") == "compaction_pass_started"]
    compaction_passes = [event for event in events if event.get("event") == "compaction_pass_completed"]
    continuation_events = [event for event in events if event.get("event") == "model_output_continuation_started"]
    proactive_episode_ids = {
        event.get("episode_id")
        for event in events
        if event.get("event") == "compaction_episode_started" and event.get("trigger") == "calculator"
    }
    emergency_episode_ids = {
        event.get("episode_id")
        for event in events
        if event.get("event") == "provider_context_overflow"
    } | {
        event.get("episode_id")
        for event in events
        if event.get("event") == "compaction_episode_started"
        and event.get("trigger") == "provider_context_overflow"
    }
    answer_failures = [event for event in events if event.get("event") == "answer_validation_failed"]
    answer_categories = sorted({
        str(error.get("category"))
        for event in answer_failures
        for error in (event.get("errors") or [])
        if isinstance(error, dict) and error.get("category")
    })
    prompt_events = [
        event
        for event in events
        if event.get("event") in {"system_prompt_rendered", "system_prompt_replaced"}
    ]
    return {
        "stop_reason": stop_reason,
        "turns": {
            "used": turns,
            "soft_limit": limits.soft_turn_limit or None,
            "hard_limit": limits.hard_turn_limit or None,
            "soft_limit_enabled": limits.soft_turn_limit > 0,
            "hard_limit_enabled": limits.hard_turn_limit > 0,
            "soft_limit_reached": counts["soft_turn_limit_reached"] > 0,
            "hard_limit_reached": counts["hard_turn_limit_reached"] > 0,
        },
        "cost_budget": cost_budget,
        "answer_validation": {
            **answer_contract,
            "attempts": counts["answer_validation_started"],
            "failures": counts["answer_validation_failed"],
            "valid": counts["answer_validation_completed"] > 0,
            "error_categories": answer_categories,
        },
        "system_prompt": {
            "initial_sha256": prompt_events[0].get("prompt_sha256") if prompt_events else None,
            "final_sha256": prompt_events[-1].get("prompt_sha256") if prompt_events else None,
            "replacements": max(0, len(prompt_events) - 1),
        },
        "compaction": {
            "proactive_episodes": len(proactive_episode_ids - {None}),
            "emergency_episodes": len(emergency_episode_ids - {None}),
            "total_passes": len(compaction_passes_started),
            "recursive_passes": sum(
                int(event.get("recursive_passes") or 0) > 0 for event in compaction_passes_started
            ),
            "summary_attempts": sum(int(event.get("summary_attempts") or 0) for event in compaction_passes),
            "summary_failures": sum(int(event.get("summary_failures") or 0) for event in compaction_passes),
            "degraded_passes": sum(bool(event.get("degraded")) for event in compaction_passes),
            "no_progress_failures": sum(
                event.get("event") == "compaction_pass_failed"
                and event.get("failure_category") == "COMPACTION_NO_PROGRESS"
                for event in events
            ),
            "limit_failures": counts["compaction_limit_reached"],
        },
        "output_continuation": {
            "truncated_responses": counts["model_output_truncated"],
            "continuation_requests": len(continuation_events),
            "completed": counts["model_output_continuation_completed"] > 0,
            "failures": counts["model_output_continuation_failed"],
        },
        "events": len(events),
        "cell_successes": counts["cell_completed"],
        "cell_python_errors": counts["cell_python_error"],
        "cell_timeouts": counts["cell_timeout"],
        "interrupts_completed": counts["kernel_interrupt_completed"],
        "interrupts_failed": counts["kernel_interrupt_failed"],
        "kernel_starts": counts["kernel_started"],
        "checkpoints_created": counts["kernel_checkpoint_created"],
        "checkpoints_failed": counts["kernel_checkpoint_failed"],
        "checkpoints_pruned": counts["kernel_checkpoint_pruned"],
        "restores_completed": counts["kernel_restore_completed"],
        "restores_partial": counts["kernel_restore_partially_completed"],
        "clean_kernel_recoveries": counts["kernel_fresh_start_after_restore_failure"],
        "tool_calls": counts["host_tool_call"],
        "compactions": counts["conversation_compacted"],
        "compaction_failures": counts["compaction_pass_failed"] + counts["compaction_limit_reached"],
        "model_usage": dict(usage),
        "model_cost": cost_budget["used_usd"],
    }
