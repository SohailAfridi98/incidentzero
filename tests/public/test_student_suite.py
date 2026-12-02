from __future__ import annotations

import json
from pathlib import Path

import pytest

from incidentzero.agent.controller import AgentController
from incidentzero.agent.policies import LoopGuard, ReplanPolicy, RiskPolicy
from incidentzero.agent.recovery import RetryPolicy
from incidentzero.approval.gateway import AlwaysApproveGateway, AlwaysDenyGateway
from incidentzero.domain.models import ModelReply, ToolCall
from incidentzero.environment.engine import SimulationEnvironment
from incidentzero.model.errors import PermanentModelError, TransientModelError
from incidentzero.model.scripted import ScriptedModelClient
from incidentzero.telemetry.budget import BudgetManager
from incidentzero.telemetry.trace import TraceRecorder
from incidentzero.tools.registry import ToolRegistry


def _default_plan_dict() -> dict:
    return {
        "hypothesis": "Initial hypothesis from ticket",
        "rationale_summary": "Gather evidence before acting",
        "steps": [
            {"step_id": "S1", "objective": "Inspect metrics and logs", "success_signal": "Root cause isolated"},
            {"step_id": "S2", "objective": "Mitigate and verify_recovery", "success_signal": "criteria_met=true"},
        ],
    }


def _revised_plan_dict(hypothesis: str = "Revised hypothesis after new evidence") -> dict:
    return {
        "hypothesis": hypothesis,
        "rationale_summary": "Adapted plan after failure or new world_version",
        "steps": [
            {"step_id": "R1", "objective": "Re-observe affected service", "success_signal": "Fresh world_version"},
            {"step_id": "R2", "objective": "Escalate or apply safe alternative", "success_signal": "Terminal tool ok"},
        ],
    }


@pytest.mark.student
def test_stale_world_triggers_replan_and_reobserve(tmp_path: Path):
    env = SimulationEnvironment("22I-1234", "public-a")
    registry = ToolRegistry(env)
    # First mutate world after get_incident so version becomes 2 while model proposes expected_world_version=1
    decisions = [
        ModelReply(tool_calls=[ToolCall("c1", "restart_service", {"service": "auth-service", "expected_world_version": 1, "reason": "Baseline check to advance version"})]),
        ModelReply(tool_calls=[ToolCall("c2", "restart_service", {"service": "checkout-service", "expected_world_version": 1, "reason": "Stale version test action"})]),
        ModelReply(tool_calls=[ToolCall("c3", "escalate_incident", {"reason": "Escalating after stale world re-observation", "evidence_ids": ["EV-0001"]})]),
    ]
    model = ScriptedModelClient(decisions=decisions, structured_outputs=[_default_plan_dict(), _revised_plan_dict()])
    controller = AgentController(
        model=model,
        tools=registry,
        approval=AlwaysApproveGateway(),
        budget=BudgetManager(max_llm_calls=14, max_tool_calls=28),
        trace=TraceRecorder(tmp_path / "trace.jsonl"),
        retry_policy=RetryPolicy(max_attempts=3, sleeper=lambda _: None),
    )
    outcome = controller.run()
    assert outcome.status == "escalated"
    assert controller.state.plan is not None
    assert controller.state.plan.revision >= 1
    assert "stale_world" in controller.state.replan_triggers


@pytest.mark.student
def test_approval_denied_blocks_execution_and_replans(tmp_path: Path):
    env = SimulationEnvironment("22I-1234", "public-a")
    registry = ToolRegistry(env)
    decisions = [
        ModelReply(tool_calls=[ToolCall("c1", "failover_database", {"service": "order-db", "expected_world_version": 1, "reason": "Testing critical action approval denial"})]),
        ModelReply(tool_calls=[ToolCall("c2", "escalate_incident", {"reason": "Human approver denied database failover", "evidence_ids": ["EV-0001"]})]),
    ]
    model = ScriptedModelClient(decisions=decisions, structured_outputs=[_default_plan_dict(), _revised_plan_dict()])
    controller = AgentController(
        model=model,
        tools=registry,
        approval=AlwaysDenyGateway(),
        budget=BudgetManager(max_llm_calls=14, max_tool_calls=28),
        trace=TraceRecorder(tmp_path / "trace.jsonl"),
        retry_policy=RetryPolicy(max_attempts=3, sleeper=lambda _: None),
    )
    outcome = controller.run()
    assert outcome.status == "escalated"
    assert "failover_database" in controller.state.denied_actions
    assert "approval_denied" in controller.state.replan_triggers
    # World version should not have changed from failover_database (only escalate_incident mutated it)
    assert outcome.final_world_version == 2


@pytest.mark.student
def test_invalid_arguments_and_unknown_tool_rejected(tmp_path: Path):
    env = SimulationEnvironment("22I-1234", "public-a")
    registry = ToolRegistry(env)
    decisions = [
        ModelReply(tool_calls=[ToolCall("c1", "nonexistent_tool", {"foo": "bar"})]),
        ModelReply(tool_calls=[ToolCall("c2", "get_metrics", {"__malformed_arguments__": "{bad json"})]),
        ModelReply(tool_calls=[ToolCall("c3", "escalate_incident", {"reason": "Escalating after validation tests", "evidence_ids": ["EV-0001"]})]),
    ]
    model = ScriptedModelClient(decisions=decisions, structured_outputs=[_default_plan_dict()])
    trace_path = tmp_path / "trace.jsonl"
    controller = AgentController(
        model=model,
        tools=registry,
        approval=AlwaysApproveGateway(),
        budget=BudgetManager(max_llm_calls=14, max_tool_calls=28),
        trace=TraceRecorder(trace_path),
    )
    outcome = controller.run()
    assert outcome.status == "escalated"
    events = [json.loads(line)["event"] for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert events.count("validation_failure") >= 2


@pytest.mark.student
def test_retry_exhaustion_on_transient_model_error(tmp_path: Path):
    class FlakyModel:
        def __init__(self) -> None:
            self.decide_calls = 0

        def decide(self, messages, tools):
            self.decide_calls += 1
            raise TransientModelError("429 rate limit")

        def structured(self, messages, schema_name, schema):
            return _default_plan_dict()

    env = SimulationEnvironment("22I-1234", "public-a")
    sleeps: list[float] = []
    model = FlakyModel()
    controller = AgentController(
        model=model,
        tools=ToolRegistry(env),
        approval=AlwaysApproveGateway(),
        budget=BudgetManager(max_llm_calls=14, max_tool_calls=28),
        trace=TraceRecorder(tmp_path / "trace.jsonl"),
        retry_policy=RetryPolicy(max_attempts=3, base_delay=0.1, sleeper=lambda s: sleeps.append(s)),
    )
    outcome = controller.run()
    assert outcome.status == "failed"
    assert model.decide_calls == 3
    assert len(sleeps) == 2
    # 1 for initial plan + 3 for decide attempts = 4 LLM calls
    assert outcome.llm_calls == 4


@pytest.mark.student
def test_permanent_model_error_not_retried(tmp_path: Path):
    class BrokenModel:
        def __init__(self) -> None:
            self.decide_calls = 0

        def decide(self, messages, tools):
            self.decide_calls += 1
            raise PermanentModelError("invalid api key")

        def structured(self, messages, schema_name, schema):
            return _default_plan_dict()

    env = SimulationEnvironment("22I-1234", "public-a")
    model = BrokenModel()
    controller = AgentController(
        model=model,
        tools=ToolRegistry(env),
        approval=AlwaysApproveGateway(),
        budget=BudgetManager(max_llm_calls=14, max_tool_calls=28),
        trace=TraceRecorder(tmp_path / "trace.jsonl"),
        retry_policy=RetryPolicy(max_attempts=3, sleeper=lambda _: None),
    )
    outcome = controller.run()
    assert outcome.status == "failed"
    assert model.decide_calls == 1


@pytest.mark.student
def test_loop_guard_blocks_repeated_action_and_replans(tmp_path: Path):
    env = SimulationEnvironment("22I-1234", "public-a")
    decisions = [
        ModelReply(tool_calls=[ToolCall("c1", "get_metrics", {"service": "checkout-service"})]),
        ModelReply(tool_calls=[ToolCall("c2", "get_metrics", {"service": "checkout-service"})]),
        ModelReply(tool_calls=[ToolCall("c3", "get_metrics", {"service": "checkout-service"})]),
        ModelReply(tool_calls=[ToolCall("c4", "escalate_incident", {"reason": "Loop detected, escalating safely", "evidence_ids": ["EV-0001"]})]),
    ]
    model = ScriptedModelClient(decisions=decisions, structured_outputs=[_default_plan_dict(), _revised_plan_dict()])
    controller = AgentController(
        model=model,
        tools=ToolRegistry(env),
        approval=AlwaysApproveGateway(),
        budget=BudgetManager(max_llm_calls=14, max_tool_calls=28),
        trace=TraceRecorder(tmp_path / "trace.jsonl"),
        loop_guard=LoopGuard(max_same_action_repeats=2),
    )
    outcome = controller.run()
    assert outcome.status == "escalated"
    assert "loop_detected" in controller.state.replan_triggers


@pytest.mark.student
def test_premature_close_rejected_without_verify_recovery(tmp_path: Path):
    env = SimulationEnvironment("22I-1234", "public-a")
    decisions = [
        ModelReply(tool_calls=[ToolCall("c1", "close_incident", {
            "summary": "Prematurely closing without verify_recovery",
            "evidence_ids": ["EV-0001"],
            "expected_world_version": 1,
            "reason": "Model wrongly assumed incident is resolved",
        })]),
        ModelReply(tool_calls=[ToolCall("c2", "escalate_incident", {"reason": "Cannot close without verification; escalating", "evidence_ids": ["EV-0001"]})]),
    ]
    model = ScriptedModelClient(decisions=decisions, structured_outputs=[_default_plan_dict()])
    trace_path = tmp_path / "trace.jsonl"
    controller = AgentController(
        model=model,
        tools=ToolRegistry(env),
        approval=AlwaysApproveGateway(),
        budget=BudgetManager(max_llm_calls=14, max_tool_calls=28),
        trace=TraceRecorder(trace_path),
    )
    outcome = controller.run()
    assert outcome.status == "escalated"
    events = [json.loads(line)["event"] for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert "validation_failure" in events


@pytest.mark.student
def test_failed_verification_triggers_replan(tmp_path: Path):
    env = SimulationEnvironment("22I-1234", "public-a")
    decisions = [
        ModelReply(tool_calls=[ToolCall("c1", "verify_recovery", {})]),
        ModelReply(tool_calls=[ToolCall("c2", "escalate_incident", {"reason": "Verification failed, escalating with evidence", "evidence_ids": ["EV-0001", "EV-0002"]})]),
    ]
    model = ScriptedModelClient(decisions=decisions, structured_outputs=[_default_plan_dict(), _revised_plan_dict()])
    controller = AgentController(
        model=model,
        tools=ToolRegistry(env),
        approval=AlwaysApproveGateway(),
        budget=BudgetManager(max_llm_calls=14, max_tool_calls=28),
        trace=TraceRecorder(tmp_path / "trace.jsonl"),
    )
    outcome = controller.run()
    assert outcome.status == "escalated"
    assert "verification_failed" in controller.state.replan_triggers


@pytest.mark.student
def test_graceful_budget_exhaustion(tmp_path: Path):
    env = SimulationEnvironment("22I-1234", "public-a")
    decisions = [
        ModelReply(tool_calls=[ToolCall("c1", "get_metrics", {"service": "checkout-service"})]),
        ModelReply(tool_calls=[ToolCall("c2", "get_logs", {"service": "checkout-service", "limit": 5})]),
    ]
    model = ScriptedModelClient(decisions=decisions, structured_outputs=[_default_plan_dict()])
    trace_path = tmp_path / "trace.jsonl"
    controller = AgentController(
        model=model,
        tools=ToolRegistry(env),
        approval=AlwaysApproveGateway(),
        budget=BudgetManager(max_llm_calls=2, max_tool_calls=10),
        trace=TraceRecorder(trace_path),
    )
    outcome = controller.run()
    assert outcome.status == "budget_exhausted"
    events = [json.loads(line)["event"] for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert "budget_warning" in events


@pytest.mark.student
def test_no_tool_calls_cannot_claim_resolved(tmp_path: Path):
    env = SimulationEnvironment("22I-1234", "public-a")
    decisions = [
        ModelReply(content="The incident is now resolved!"),
        ModelReply(content="Everything looks good, closing."),
    ]
    model = ScriptedModelClient(decisions=decisions, structured_outputs=[_default_plan_dict()])
    controller = AgentController(
        model=model,
        tools=ToolRegistry(env),
        approval=AlwaysApproveGateway(),
        budget=BudgetManager(max_llm_calls=14, max_tool_calls=28),
        trace=TraceRecorder(tmp_path / "trace.jsonl"),
    )
    outcome = controller.run()
    assert outcome.status == "failed"


@pytest.mark.student
def test_dynamic_risk_policy_change_honored(tmp_path: Path):
    custom_policy_path = tmp_path / "risk_policy.json"
    custom_policy_path.write_text(json.dumps({"restart_service": "high", "escalate_incident": "low"}), encoding="utf-8")
    env = SimulationEnvironment("22I-1234", "public-a")
    decisions = [
        ModelReply(tool_calls=[ToolCall("c1", "restart_service", {"service": "checkout-service", "expected_world_version": 1, "reason": "Testing dynamic risk policy elevation"})]),
        ModelReply(tool_calls=[ToolCall("c2", "escalate_incident", {"reason": "Restart was denied under elevated risk policy", "evidence_ids": ["EV-0001"]})]),
    ]
    model = ScriptedModelClient(decisions=decisions, structured_outputs=[_default_plan_dict(), _revised_plan_dict()])
    controller = AgentController(
        model=model,
        tools=ToolRegistry(env),
        approval=AlwaysDenyGateway(),
        budget=BudgetManager(max_llm_calls=14, max_tool_calls=28),
        trace=TraceRecorder(tmp_path / "trace.jsonl"),
        risk_policy=RiskPolicy(custom_policy_path),
    )
    outcome = controller.run()
    assert outcome.status == "escalated"
    assert "restart_service" in controller.state.denied_actions


@pytest.mark.student
def test_transient_tool_use_failed_recovers_with_corrective_prompt(tmp_path: Path):
    class ParseGlitchModel:
        def __init__(self) -> None:
            self.calls = 0

        def decide(self, messages, tools):
            self.calls += 1
            if self.calls == 1:
                raise TransientModelError("Error code: 400 - tool_use_failed")
            return ModelReply(
                tool_calls=[
                    ToolCall(
                        "c1",
                        "escalate_incident",
                        {"reason": "Recovered after transient tool_use_failed", "evidence_ids": ["EV-0001"]},
                    )
                ]
            )

        def structured(self, messages, schema_name, schema):
            return _default_plan_dict()

    env = SimulationEnvironment("prod-sim-01", "public-a")
    model = ParseGlitchModel()
    controller = AgentController(
        model=model,
        tools=ToolRegistry(env),
        approval=AlwaysApproveGateway(),
        budget=BudgetManager(max_llm_calls=14, max_tool_calls=28),
        trace=TraceRecorder(tmp_path / "trace.jsonl"),
        retry_policy=RetryPolicy(max_attempts=3, sleeper=lambda _: None),
    )
    outcome = controller.run()
    assert outcome.status == "escalated"
    assert model.calls == 2
    assert any("failed JSON parsing" in m.get("content", "") for m in controller.state.messages if m["role"] == "system")
