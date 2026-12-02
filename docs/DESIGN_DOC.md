# IncidentZero — Technical Design Document

## 1. Executive Summary & Design Philosophy

IncidentZero is a bounded autonomous Site Reliability Engineering (SRE) runtime designed around a single core principle: **an LLM is a probabilistic proposal engine, never an authoritative execution engine.**

In production-adjacent incident response, autonomous agents face partial observability, shifting system state, rate-limited inference APIs, malformed tool arguments, and high-blast-radius operations (e.g., database failovers or deployment rollbacks). IncidentZero addresses these challenges by keeping all state management, schema validation, optimistic concurrency, human-in-the-loop authorization, loop detection, budget accounting, and stopping invariants in deterministic Python code.

## 2. System Architecture & Separation of Concerns

| Layer | Module(s) | Responsibility |
| :--- | :--- | :--- |
| **Inference & Planning** | `GroqModelClient`, `ScriptedModelClient`, `Planner` | Interprets telemetry, generates structured plans (`PLAN_SCHEMA`), proposes single tool calls, and revises hypotheses on new evidence. |
| **Control Plane** | `AgentController`, `AgentState` | Orchestrates the `Observe -> Plan -> Act -> Validate -> Approve -> Execute -> Verify -> Re-plan/Stop` loop and maintains explicit runtime state outside raw chat history. |
| **Policy & Guardrails** | `RiskPolicy`, `ReplanPolicy`, `LoopGuard`, `RetryPolicy` | Enforces dynamic risk classification, failure-class routing, canonical action fingerprinting, and bounded exponential backoff. |
| **Validation Boundary** | `ToolRegistry` | Validates every proposed tool name and argument payload against strict JSON Schema (`Draft202012Validator`) before execution. |
| **Authorization** | `ApprovalGateway` | Gates `high` and `critical` risk operations behind synchronous human approval; cannot be bypassed or forged by model output. |
| **Observability & Budget** | `TraceRecorder`, `BudgetManager` | Enforces hard LLM/tool call caps and emits structured JSONL audit logs (`traces/*.jsonl`) without exposing secrets. |
| **Simulated World** | `SimulationEnvironment` | Deterministic microservice checkout topology (`edge-gateway` through `order-db` and `redis-cache`) with injected faults, scheduled events, and `world_version` tracking. |

## 3. Explicit State & Structured Planning

`AgentState` (`incidentzero/agent/state.py`) tracks operational truth independently of the conversation transcript:

- **Plan & Revision:** Active `AgentPlan` with `hypothesis`, ordered `PlanStep`s (each with an explicit `success_signal`), and monotonic `revision` counter.
- **Evidence & Concurrency:** Deduplicated `evidence_ids` (`EV-XXXX`) and `latest_world_version`.
- **Verification Invariant:** `verified_recovered` (boolean) and `latest_verify_evidence_id`. Any successful mutating tool call (`restart_service`, `scale_service`, `clear_cache`, `rollback_deployment`, `failover_database`, `shift_traffic`) immediately resets `verified_recovered = False`, forcing fresh post-action verification.
- **Audit & Cost:** `denied_actions`, `replan_triggers`, and cumulative `token_usage`.

Before any remediation tool is invoked, `AgentController.run()` bootstraps with `get_incident` and calls `Planner.create()` to establish an initial grounded plan (`revision=0`). Incident ticket hints are explicitly treated as unverified leads.

## 4. Failure Taxonomy & Recovery Matrix

IncidentZero classifies every non-nominal outcome via `ReplanPolicy.classify_outcome()` and `RetryPolicy` so that transient faults are retried while structural or world-state changes trigger adaptation:

| Failure Condition | Detection Mechanism | Controller Response |
| :--- | :--- | :--- |
| **Transient LLM / API Error (429, 5xx)** | `TransientModelError` | `RetryPolicy.call_model()` retries with exponential backoff (`0.5s`, `1.0s`, ...) up to `max_consecutive_model_retries` (default `3`), consuming LLM budget per attempt. |
| **Permanent LLM / Config Error** | `PermanentModelError` | No retry; records `model_error` and terminates safely with `status="failed"`. |
| **Transient Tool Timeout** | `status="transient_error"`, `retryable=True` | Bounded local retry (up to 2 attempts, consuming tool budget) before returning error to model. |
| **Malformed Tool Call / Unknown Tool** | `__malformed_arguments__` or `ToolRegistry.validate()` | Rejected prior to simulator execution; `validation_failure` logged; corrective `validation_error` returned to model. |
| **Stale World Version** | `status="stale_precondition"` | `ReplanPolicy` triggers `Planner.revise()` (`revision += 1`) and directs the model to re-observe service state at the new `world_version`. |
| **Human Approval Denied** | `ApprovalGateway.approve() -> False` | Protected action never executes; `approval_denied` recorded in `state.denied_actions`; `Planner.revise()` pivots to safe alternatives or escalation. |
| **Action Repeated / Thrashing** | `LoopGuard.record()` | Canonical SHA-256 fingerprint (excluding `expected_world_version` and `reason`) blocks repeats beyond `max_same_action_repeats` (`2`) and triggers re-planning. |
| **Action OK but Recovery Failed** | `verify_recovery` -> `criteria_met=false` | Treated as `verification_failed`; triggers `Planner.revise()` rather than false closure. |
| **Budget Near Exhaustion** | `BudgetManager` thresholds | Logs `budget_warning` at `remaining_llm <= 3` or `remaining_tools <= 4` and instructs model to prioritize `verify_recovery + close_incident` or `escalate_incident`. |

## 5. Safety & Stopping Invariants

1. **Dynamic Risk Gating:** `RiskPolicy` loads `configs/risk_policy.json` at runtime (defaulting unknown tools to `critical`). Updating a tool's risk level in config immediately enforces `ApprovalGateway` checks without code changes.
2. **Two-Step Closure Invariant:** Natural-language claims of resolution are ignored. `close_incident` is rejected at the Python validation boundary unless `state.verified_recovered` is `True` and `close_incident` cites `state.latest_verify_evidence_id` alongside the latest `world_version`.
3. **Safe Escalation:** For unrecoverable or externally caused incidents, `escalate_incident` with collected `evidence_ids` is a first-class terminal outcome (`status="escalated"`).

## 6. Verification & Offline Test Coverage

The test suite in `tests/public/` uses `ScriptedModelClient` and deterministic simulator seeds to verify 19 test cases across infrastructure contracts and 8+ adversarial failure modes without consuming Groq API quota—covering stale-world re-planning, approval denial, unknown/malformed tool rejection, transient retry exhaustion, permanent error fail-fast, loop blocking, premature closure rejection, failed verification re-planning, budget exhaustion, no-tool-call rejection, and dynamic risk policy overrides.

## 7. Known Limitations & Future Work

1. **Single-Action-Per-Turn Execution:** The controller executes `reply.tool_calls[0]` per step (`parallel_tool_calls=False`), trading higher LLM round-trip count for simpler deterministic state transitions.
2. **Semantic Cycle Detection:** `LoopGuard` catches repeated identical/parameter-equivalent calls, but does not yet detect higher-order alternating observation cycles across distinct tools.
3. **Synchronous Tool Retries:** Transient tool retries run immediately without jittered backoff.
4. **Structured Fallback Granularity:** When `Planner.revise()` falls back deterministically (e.g., if structured output fails), it generates generic re-observe/escalate steps rather than service-specific subgoals.
