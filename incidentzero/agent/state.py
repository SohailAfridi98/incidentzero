from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from incidentzero.domain.models import AgentPlan


@dataclass
class AgentState:
    messages: list[dict[str, Any]] = field(default_factory=list)
    plan: AgentPlan | None = None
    evidence_ids: list[str] = field(default_factory=list)
    latest_world_version: int | None = None
    last_tool_results: list[dict[str, Any]] = field(default_factory=list)
    repeated_actions: dict[str, int] = field(default_factory=dict)
    status: str = "running"
    verified_recovered: bool = False
    latest_verify_evidence_id: str | None = None
    denied_actions: list[str] = field(default_factory=list)
    replan_triggers: list[str] = field(default_factory=list)
    token_usage: dict[str, int] = field(
        default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    )

    def observe_result(self, result: dict[str, Any]) -> None:
        evidence = result.get("evidence_id")
        if evidence and evidence not in self.evidence_ids:
            self.evidence_ids.append(evidence)
        version = result.get("world_version")
        if isinstance(version, int):
            self.latest_world_version = version
        self.last_tool_results.append(result)
        self.last_tool_results = self.last_tool_results[-8:]

    def add_usage(self, usage: dict[str, int]) -> None:
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            self.token_usage[key] = self.token_usage.get(key, 0) + int(usage.get(key, 0) or 0)

    def summary_for_planner(self) -> str:
        recent = [
            {
                "tool": r.get("tool"),
                "status": r.get("status"),
                "world_version": r.get("world_version"),
                "evidence_id": r.get("evidence_id"),
                "message": r.get("message"),
                "data": r.get("data"),
            }
            for r in self.last_tool_results[-5:]
        ]
        return (
            f"world_version={self.latest_world_version}, "
            f"evidence_count={len(self.evidence_ids)}, "
            f"verified_recovered={self.verified_recovered}, "
            f"denied_actions={self.denied_actions}, "
            f"recent_results={recent}"
        )
