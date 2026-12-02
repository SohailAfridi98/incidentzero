from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from incidentzero.approval.gateway import ApprovalGateway
from incidentzero.domain.models import AgentOutcome, ModelReply, ToolCall
from incidentzero.model.base import ModelClient
from incidentzero.model.errors import PermanentModelError, TransientModelError
from incidentzero.telemetry.budget import BudgetExceeded, BudgetManager
from incidentzero.telemetry.trace import TraceRecorder
from incidentzero.tools.registry import ToolRegistry

from .planner import Planner
from .policies import LoopGuard, ReplanPolicy, RiskPolicy
from .prompts import SYSTEM_PROMPT
from .recovery import RetryPolicy
from .state import AgentState


def _load_limits(config_path: str | Path = "configs/limits.json") -> dict[str, int]:
    defaults = {
        "max_llm_calls": 14,
        "max_tool_calls": 28,
        "max_consecutive_model_retries": 3,
        "max_same_action_repeats": 2,
        "max_runtime_seconds": 120,
        "warning_llm_calls_remaining": 3,
    }
    path = Path(config_path)
    if not path.exists():
        alt = Path(__file__).resolve().parents[2] / config_path
        if alt.exists():
            path = alt
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            defaults.update({k: int(v) for k, v in loaded.items() if isinstance(v, (int, float))})
        except Exception:
            pass
    return defaults


class AgentController:
    """Bounded autonomous SRE incident-response controller."""

    MUTATING_TOOLS = {
        "restart_service",
        "scale_service",
        "clear_cache",
        "rollback_deployment",
        "failover_database",
        "shift_traffic",
    }

    def __init__(
        self,
        model: ModelClient,
        tools: ToolRegistry,
        approval: ApprovalGateway,
        budget: BudgetManager,
        trace: TraceRecorder,
        risk_policy: RiskPolicy | None = None,
        retry_policy: RetryPolicy | None = None,
        loop_guard: LoopGuard | None = None,
        replan_policy: ReplanPolicy | None = None,
        max_runtime_seconds: int | None = None,
    ) -> None:
        self.limits = _load_limits()
        if max_runtime_seconds is not None:
            self.limits['max_runtime_seconds'] = int(max_runtime_seconds)
        self.model = model
        self.tools = tools
        self.approval = approval
        self.budget = budget
        self.trace = trace
        self.state = AgentState()
        self.planner = Planner(model)
        self.risk = risk_policy or RiskPolicy()
        self.replan_policy = replan_policy or ReplanPolicy()
        self.loop_guard = loop_guard or LoopGuard(
            max_same_action_repeats=self.limits.get("max_same_action_repeats", 2)
        )
        self.retry_policy = retry_policy or RetryPolicy(
            max_attempts=self.limits.get("max_consecutive_model_retries", 3)
        )
        self._budget_warned = False
        self._time_warned = False
        self._approval_wait_s = 0.0

    def _outcome(self, status: str, summary: str) -> AgentOutcome:
        self.state.status = status
        self.trace.record(
            "terminal_result",
            {
                "status": status,
                "summary": summary,
                "llm_calls": self.budget.llm_calls,
                "tool_calls": self.budget.tool_calls,
                "final_world_version": self.state.latest_world_version,
                "evidence_count": len(self.state.evidence_ids),
                "token_usage": self.state.token_usage,
            },
        )
        return AgentOutcome(
            status=status,
            summary=summary,
            llm_calls=self.budget.llm_calls,
            tool_calls=self.budget.tool_calls,
            final_world_version=self.state.latest_world_version,
            evidence_ids=list(self.state.evidence_ids),
            trace_path=str(self.trace.path),
        )

    def _compact_old_tool_messages(self) -> None:
        # Keep the system/user prefix and the last 6 messages intact; truncate older tool payloads.
        if len(self.state.messages) <= 10:
            return
        for msg in self.state.messages[3:-6]:
            if msg.get("role") == "tool" and isinstance(msg.get("content"), str) and len(msg["content"]) > 350:
                msg["content"] = msg["content"][:320] + "...[truncated]"

    def _model_decide(self) -> ModelReply:
        self._compact_old_tool_messages()
        def _attempt() -> ModelReply:
            self.budget.consume_llm()
            return self.model.decide(self.state.messages, self.tools.groq_tools)

        def _on_retry(attempt: int, delay: float, exc: Exception) -> None:
            err_str = str(exc)
            self.trace.record(
                "retry_event",
                {"target": "model_decide", "attempt": attempt, "delay_s": delay, "error": err_str},
            )
            if "tool_use_failed" in err_str or "output_parse_failed" in err_str:
                self.state.messages.append({
                    "role": "system",
                    "content": (
                        "Your previous tool call failed JSON parsing. "
                        "Emit exactly one valid tool call with strict JSON arguments "
                        "(for zero-parameter tools like verify_recovery, pass {} — never {\"\"})."
                    ),
                })

        reply = self.retry_policy.call_model(_attempt, on_retry=_on_retry)
        if reply.usage:
            self.state.add_usage(reply.usage)
        return reply

    def _create_plan_with_retry(self, incident: dict[str, Any]) -> None:
        def _attempt():
            self.budget.consume_llm()
            return self.planner.create(incident)

        def _on_retry(attempt: int, delay: float, exc: Exception) -> None:
            self.trace.record(
                "retry_event",
                {"target": "planner_create", "attempt": attempt, "delay_s": delay, "error": str(exc)},
            )

        self.state.plan = self.retry_policy.call_model(_attempt, on_retry=_on_retry)
        self.trace.record("plan_created", {"plan": asdict(self.state.plan)})

    def _revise_plan(self, trigger: dict[str, Any]) -> None:
        if self.state.plan is None or self.budget.remaining_llm < 2:
            return
        self.trace.record("replan_triggered", trigger)

        def _attempt():
            self.budget.consume_llm()
            return self.planner.revise(self.state.plan, trigger, self.state.summary_for_planner())

        def _on_retry(attempt: int, delay: float, exc: Exception) -> None:
            self.trace.record(
                "retry_event",
                {"target": "planner_revise", "attempt": attempt, "delay_s": delay, "error": str(exc)},
            )

        revised = self.retry_policy.call_model(_attempt, on_retry=_on_retry)
        self.state.plan = revised
        self.state.replan_triggers.append(str(trigger.get("classification", "unknown")))
        self.trace.record("plan_revised", {"revision": revised.revision, "plan": asdict(revised)})
        self.state.messages.append({
            "role": "system",
            "content": (
                f"Plan revised (rev {revised.revision}) due to {trigger.get('classification')}: "
                f"hypothesis='{revised.hypothesis}'. Follow updated steps and latest world_version={self.state.latest_world_version}."
            ),
        })

    def _validation_error(self, tool_name: str, message: str) -> dict[str, Any]:
        err = {
            "status": "validation_error",
            "tool": tool_name,
            "world_version": self.state.latest_world_version,
            "evidence_id": None,
            "data": None,
            "retryable": False,
            "message": message,
        }
        self.trace.record("validation_failure", {"tool": tool_name, "message": message})
        return err

    def _execute_tool_call(self, call: ToolCall) -> dict[str, Any]:
        """Validate, check loop guard, enforce approval, execute with bounded retry, and trace."""
        self.budget.consume_tool()

        if not isinstance(call.arguments, dict) or "__malformed_arguments__" in call.arguments:
            return self._validation_error(
                call.name,
                "Malformed JSON tool arguments. Provide a valid JSON object matching the tool schema.",
            )

        ok, error = self.tools.validate(call.name, call.arguments)
        if not ok:
            return self._validation_error(call.name, error or "Tool schema validation failed.")

        # Enforce R10: close_incident requires prior verify_recovery with criteria_met=True
        if call.name == "close_incident":
            if not self.state.verified_recovered or not self.state.latest_verify_evidence_id:
                return self._validation_error(
                    call.name,
                    "Cannot close_incident before verify_recovery confirms criteria_met=true.",
                )
            cited = call.arguments.get("evidence_ids") or []
            if self.state.latest_verify_evidence_id not in cited:
                return self._validation_error(
                    call.name,
                    f"close_incident must cite the latest verify_recovery evidence_id ({self.state.latest_verify_evidence_id}).",
                )

        # Enforce R9: Loop detection
        if self.loop_guard.record(call.name, call.arguments):
            loop_obs = {
                "status": "loop_detected",
                "tool": call.name,
                "world_version": self.state.latest_world_version,
                "evidence_id": None,
                "data": None,
                "retryable": False,
                "message": f"LoopGuard blocked repeated {call.name}. Re-observe state, choose a different action, or escalate.",
            }
            self.trace.record("loop_detected", {"tool": call.name, "arguments": call.arguments})
            return loop_obs

        # Enforce R7: Human approval for High/Critical risk tools
        if self.risk.requires_human_approval(call.name):
            justification = str(call.arguments.get("reason", ""))
            if self.state.plan:
                justification = f"{justification} | Hypothesis: {self.state.plan.hypothesis}"
            self.trace.record(
                "approval_request",
                {"tool": call.name, "arguments": call.arguments, "risk": self.risk.risk(call.name).value},
            )
            t_ap = time.monotonic()
            approved = self.approval.approve(call.name, call.arguments, justification)
            self._approval_wait_s += time.monotonic() - t_ap
            self.trace.record("approval_result", {"tool": call.name, "approved": approved})
            if not approved:
                self.state.denied_actions.append(call.name)
                return {
                    "status": "approval_denied",
                    "tool": call.name,
                    "world_version": self.state.latest_world_version,
                    "evidence_id": None,
                    "data": None,
                    "retryable": False,
                    "message": f"Human approver denied {call.name}. Do not retry it; revise plan or escalate.",
                }

        # Execute with bounded retry for transient tool errors
        result = self.tools.execute(call.name, call.arguments)
        tool_retries = 0
        while (
            result.get("status") == "transient_error"
            and result.get("retryable") is True
            and tool_retries < 2
            and self.budget.remaining_tools > 1
        ):
            tool_retries += 1
            self.trace.record(
                "retry_event",
                {"target": f"tool:{call.name}", "attempt": tool_retries, "message": result.get("message")},
            )
            self.budget.consume_tool()
            result = self.tools.execute(call.name, call.arguments)

        # Update verification state
        if call.name == "verify_recovery" and result.get("status") == "ok":
            data = result.get("data") or {}
            self.state.verified_recovered = bool(data.get("criteria_met", False))
            if self.state.verified_recovered:
                self.state.latest_verify_evidence_id = result.get("evidence_id")
        elif call.name in self.MUTATING_TOOLS and result.get("status") == "ok":
            self.state.verified_recovered = False

        self.trace.record(
            "tool_result",
            {"call": {"name": call.name, "arguments": call.arguments}, "result": result},
        )
        return result

    def _append_assistant(self, reply: ModelReply) -> None:
        msg: dict[str, Any] = {"role": "assistant", "content": reply.content}
        if reply.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for call in reply.tool_calls
            ]
        self.state.messages.append(msg)

    def _append_tool_result(self, call: ToolCall, result: dict[str, Any]) -> None:
        self.state.messages.append({
            "role": "tool",
            "tool_call_id": call.id,
            "content": json.dumps(result, ensure_ascii=False),
        })

    def run(self) -> AgentOutcome:
        start_time = time.monotonic()
        max_runtime = self.limits.get("max_runtime_seconds", 120)
        warn_llm = self.limits.get("warning_llm_calls_remaining", 3)

        self.state.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "Investigate the active production incident, mitigate it safely, verify recovery, then close it; otherwise escalate with evidence.",
            },
        ]
        try:
            # Bootstrap with real incident observation
            self.budget.consume_tool()
            incident = self.tools.execute("get_incident", {})
            self.state.observe_result(incident)
            self.trace.record("bootstrap_incident", incident)
            self.state.messages.append({
                "role": "system",
                "content": f"Current incident evidence: {json.dumps(incident, ensure_ascii=False)}",
            })

            self._create_plan_with_retry(incident)
            self.state.messages.append({
                "role": "system",
                "content": f"Initial explicit plan (rev 0): hypothesis='{self.state.plan.hypothesis}', steps={[s.objective for s in self.state.plan.steps]}",
            })

            no_tool_strikes = 0
            while self.budget.remaining_llm > 0 and self.budget.remaining_tools > 0:
                elapsed = (time.monotonic() - start_time) - self._approval_wait_s
                if elapsed > max_runtime:
                    return self._outcome("aborted", "Wall-clock runtime limit exceeded.")

                if not self._time_warned and elapsed > max(10, max_runtime - 25):
                    self._time_warned = True
                    self.trace.record("runtime_warning", {"elapsed_s": round(elapsed, 2), "max_runtime_s": max_runtime})
                    self.state.messages.append({
                        "role": "system",
                        "content": (
                            f"LOW TIME WARNING ({round(max_runtime - elapsed, 1)}s left): "
                            "Prioritize verify_recovery + close_incident if fixed, or escalate_incident immediately."
                        ),
                    })

                if not self._budget_warned and (self.budget.remaining_llm <= warn_llm or self.budget.remaining_tools <= 4):
                    self._budget_warned = True
                    self.trace.record(
                        "budget_warning",
                        {"remaining_llm": self.budget.remaining_llm, "remaining_tools": self.budget.remaining_tools},
                    )
                    self.state.messages.append({
                        "role": "system",
                        "content": (
                            f"LOW BUDGET WARNING: {self.budget.remaining_llm} LLM calls and {self.budget.remaining_tools} tool calls left. "
                            "Prioritize verify_recovery + close_incident if fixed, or escalate_incident with collected evidence."
                        ),
                    })

                reply = self._model_decide()
                self._append_assistant(reply)
                self.trace.record(
                    "model_reply",
                    {
                        "content": reply.content,
                        "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in reply.tool_calls],
                        "usage": reply.usage,
                    },
                )

                if not reply.tool_calls:
                    no_tool_strikes += 1
                    if no_tool_strikes >= 2 or self.budget.remaining_llm <= 0:
                        return self._outcome(
                            "failed",
                            "Model stopped without issuing a required terminal tool call (close_incident or escalate_incident).",
                        )
                    self.state.messages.append({
                        "role": "system",
                        "content": (
                            "Natural-language output does not resolve or close an incident. "
                            "You must invoke verify_recovery + close_incident, or escalate_incident."
                        ),
                    })
                    continue

                no_tool_strikes = 0
                call = reply.tool_calls[0]
                result = self._execute_tool_call(call)
                self.state.observe_result(result)
                self._append_tool_result(call, result)

                if call.name == "close_incident" and result.get("status") == "ok":
                    return self._outcome("resolved", "Incident closed with verified simulator recovery evidence.")
                if call.name == "escalate_incident" and result.get("status") == "ok":
                    return self._outcome("escalated", "Incident safely escalated with collected evidence.")

                classification = self.replan_policy.classify_outcome(result)
                if self.replan_policy.should_replan(result):
                    self._revise_plan({
                        "classification": classification,
                        "tool": call.name,
                        "status": result.get("status"),
                        "message": result.get("message"),
                        "world_version": result.get("world_version"),
                    })
                    if classification == "stale_world":
                        self.state.messages.append({
                            "role": "system",
                            "content": f"Stale world_version detected. Re-observe the relevant service state (current world_version={self.state.latest_world_version}) before acting again.",
                        })

            return self._outcome("budget_exhausted", "Agent budget exhausted before safe termination.")
        except BudgetExceeded as exc:
            self.trace.record("budget_exhausted", {"reason": str(exc)})
            return self._outcome("budget_exhausted", str(exc))
        except (TransientModelError, PermanentModelError) as exc:
            self.trace.record("model_error", {"error": str(exc), "type": type(exc).__name__})
            return self._outcome("failed", f"Model failure: {exc}")
