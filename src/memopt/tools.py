"""Read-only round tools. Each takes a round number; 0 is the original kernel."""
from __future__ import annotations

import json
from .tool_api import RoundNumber, Tool


def agent_profile(profile: dict, round: int) -> dict:
    """The part of a saved profile that read_profile returns."""
    return {"round": round, "case": profile.get("case_id"), "kernel": profile.get("kernel_name"),
            "metrics": [{"name": m["name"], "value": m["value"], "unit": m.get("unit", ""),
                         **({"raw_value": m.get("raw_value")} if m["value"] is None else {})}
                        for m in profile.get("metrics", [])],
            "derived": profile.get("derived", []), "launch": profile.get("launch", {}),
            "missing": profile.get("missing", [])}


class RoundTools:
    def __init__(self, store, state: dict, budget):
        self.store, self.state, self.budget = store, state, budget

    def _round(self, number: int) -> dict:
        for entry in self.state["rounds"]:
            if entry["round"] == number:
                return entry
        finished = [entry["round"] for entry in self.state["rounds"]]
        raise ValueError(f"Round {number} does not exist yet; finished rounds: {finished}")

    def _profile(self, number: int) -> dict:
        entry = self._round(number)
        path = self.store.round_dir(entry["name"]) / "profile/summary.json"
        if not path.is_file():
            reason = "it failed its checks" if not entry.get("correct") else "profiling was unavailable"
            raise ValueError(f"Round {number} has no profile because {reason}")
        return json.loads(path.read_text())

    def _kernel_files(self, round: int) -> list[tuple[str, str]]:
        self.budget.check()
        entry = self._round(round)
        directory = self.store.round_dir(entry["name"]) / "kernel"
        files = []
        for name in self.state["spec"]["editable_paths"]:
            path = directory / name
            if not path.is_file():
                raise ValueError(f"Round {round} produced no kernel code")
            files.append((name, path.read_text()))
        return files

    def read_kernel(self, round: int) -> str:
        parts = []
        for name, code in self._kernel_files(round):
            numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(code.splitlines(), 1))
            parts.append(numbered if len(self.state["spec"]["editable_paths"]) == 1 else f"// file: {name}\n{numbered}")
        return "\n\n".join(parts)

    def kernel_code(self, round: int) -> str:
        """The round's kernel file exactly as written, for agents that edit it in Python."""
        return self._kernel_files(round)[0][1]

    def read_profile(self, round: int) -> str:
        self.budget.check()
        profile = self._profile(round)
        return json.dumps(agent_profile(profile, round), indent=1)

    def read_summary(self, round: int) -> str:
        self.budget.check()
        entry = self._round(round)
        directory = self.store.round_dir(entry["name"])
        summary = (directory / "summary.md").read_text() if (directory / "summary.md").is_file() else "(no summary)"
        results = json.loads((directory / "results.json").read_text())
        return f"# {entry['name']}\n\n{summary.strip()}\n\n# Results\n\n{json.dumps(results, indent=1)}"

    def for_role(self, role: str, profiled: bool) -> list[Tool]:
        kernel = Tool("read_kernel", "Read the line-numbered kernel code of a finished round.", RoundNumber, self.read_kernel)
        if role == "fixer":
            return [kernel]
        tools = [kernel]
        if profiled:
            tools.append(Tool("read_profile", "Read the measured profiler metrics, derived ratios and launch/occupancy "
                              "statistics of a correct round.", RoundNumber, self.read_profile))
        tools.append(Tool("read_summary", "Read Fixer's summary and the correctness and performance results of a round.",
                          RoundNumber, self.read_summary))
        return tools
