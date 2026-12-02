from __future__ import annotations

import json
from typing import Any

from incidentzero.domain.models import AgentPlan, PlanStep
from incidentzero.model.base import ModelClient


PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "hypothesis": {"type": "string"},
        "rationale_summary": {"type": "string"},
        "steps": {
            "type": "array",
            "minItems": 2,
            "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string"},
                    "objective": {"type": "string"},
                    "success_signal": {"type": "string"},
                },
                "required": ["step_id", "objective", "success_signal"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["hypothesis", "rationale_summary", "steps"],
    "additionalProperties": False,
}


class Planner:
    def __init__(self, model: ModelClient) -> None:
        self.model = model

    def _build_plan_from_raw(self, raw: dict[str, Any], revision: int = 0) -> AgentPlan:
        raw_steps = raw.get("steps") or []
        steps = [
            PlanStep(
                step_id=str(row.get("step_id", f"S{i+1}")),
                objective=str(row.get("objective", "")),
                success_signal=str(row.get("success_signal", "")),
                status=str(row.get("status", "pending")),
            )
            for i, row in enumerate(raw_steps)
            if isinstance(row, dict)
        ]
        if len(steps) < 2:
            steps = [
                PlanStep("S1", "Gather service metrics, logs, and deployment evidence", "Root cause or affected component identified"),
                PlanStep("S2", "Apply bounded remediation or escalate with evidence", "verify_recovery returns criteria_met=true or incident escalated"),
            ]
        return AgentPlan(
            hypothesis=str(raw.get("hypothesis", "Unverified incident; investigating telemetry.")),
            steps=steps,
            revision=revision,
            rationale_summary=str(raw.get("rationale_summary", "")),
        )

    def create(self, incident_observation: dict[str, Any], context: list[dict[str, Any]] | None = None) -> AgentPlan:
        """Create an explicit initial plan grounded in the bootstrap incident observation."""
        messages = [
            {
                "role": "system",
                "content": (
                    "Create a concise SRE investigation-and-remediation plan. "
                    "Do not assume the ticket's suspected root cause is correct. "
                    "Include at least two subgoals, a concrete success signal for each, "
                    "and a final verify_recovery + close_incident (or escalate_incident) step."
                ),
            },
            {
                "role": "user",
                "content": f"Incident observation: {json.dumps(incident_observation, ensure_ascii=False)}",
            },
        ]
        raw = self.model.structured(messages, "incident_plan", PLAN_SCHEMA)
        return self._build_plan_from_raw(raw, revision=0)

    def revise(self, current: AgentPlan, trigger: dict[str, Any], state_summary: str) -> AgentPlan:
        """Create a grounded plan revision incrementing revision and preserving evidence."""
        messages = [
            {
                "role": "system",
                "content": (
                    "Revise the SRE incident-response plan based on new evidence or a failure trigger. "
                    "Preserve valid gathered evidence, update the working hypothesis if contradicted, "
                    "avoid repeating denied/failed actions, and end with verify_recovery + close_incident or escalate_incident."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Current plan (revision {current.revision}): hypothesis='{current.hypothesis}', "
                    f"steps={[{'id': s.step_id, 'objective': s.objective, 'status': s.status} for s in current.steps]}\n"
                    f"Re-plan trigger: {json.dumps(trigger, ensure_ascii=False, default=str)}\n"
                    f"Current state summary: {state_summary}"
                ),
            },
        ]
        try:
            raw = self.model.structured(messages, "incident_plan", PLAN_SCHEMA)
            return self._build_plan_from_raw(raw, revision=current.revision + 1)
        except Exception:
            # Deterministic fallback if structured call fails or scripted outputs are exhausted
            trigger_kind = trigger.get("classification") or trigger.get("status") or "new_evidence"
            fallback_steps = [
                PlanStep("R1", f"Re-observe affected services after trigger: {trigger_kind}", "Fresh world_version and telemetry obtained"),
                PlanStep("R2", "Select safe alternative remediation or escalate_incident with evidence", "verify_recovery criteria_met=true or incident escalated"),
            ]
            return AgentPlan(
                hypothesis=f"Revised after {trigger_kind}: {current.hypothesis}",
                steps=fallback_steps,
                revision=current.revision + 1,
                rationale_summary=f"Plan revised due to {trigger_kind}. {state_summary[:180]}",
            )
