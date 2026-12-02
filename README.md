# IncidentZero — Bounded Autonomous SRE Incident Commander

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Framework-Free](https://img.shields.io/badge/agent--runtime-framework--free-emerald.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

**IncidentZero** is a framework-free, production-patterned autonomous SRE incident-response runtime built in pure Python. Rather than relying on prompt-only guardrails or opaque orchestration frameworks, IncidentZero enforces **strict separation of concerns** between the LLM (proposal & hypothesis generation) and a deterministic Python control plane (schema validation, optimistic concurrency, human-in-the-loop approval, loop detection, bounded retries, and verifiable stopping invariants).

## System Architecture

```mermaid
flowchart TD
    A["Bootstrap Incident (get_incident)"] --> B["Explicit Structured Plan (Planner.create)"]
    B --> C{"Budget & Runtime Guard"}
    C -->|"Exhausted / Timeout"| Z1["Terminate: budget_exhausted / aborted"]
    C -->|"OK"| D["LLM Proposal (RetryPolicy + Groq/Scripted)"]
    D -->|"No Tool Call"| E["Corrective Prompt / Fail Safe"]
    D -->|"Tool Call"| F["Python Execution Boundary"]
    F -->|"Schema / Close Invariant Fail"| G["validation_error -> Model"]
    F -->|"Repeated Fingerprint"| H["LoopGuard Block -> ReplanPolicy"]
    F -->|"High/Critical Risk"| I["ApprovalGateway (Human-in-the-Loop)"]
    I -->|"Denied"| J["approval_denied -> Planner.revise()"]
    I -->|"Approved / Low-Med Risk"| K["ToolRegistry.execute() -> Simulator"]
    K -->|"stale_precondition / verify_recovery=false"| L["Planner.revise() (Increment Revision)"]
    K -->|"close_incident ok"| Z2["Terminate: resolved (Evidence-Backed)"]
    K -->|"escalate_incident ok"| Z3["Terminate: escalated"]
```

## Key Engineering Features

- **Zero-Framework Deterministic Runtime:** Explicit `AgentState` (`incidentzero/agent/state.py`) tracks plan revisions, gathered `evidence_ids`, `latest_world_version`, `verified_recovered` status, `denied_actions`, and cumulative token usage independently of raw chat history.
- **Optimistic Concurrency (`world_version`):** Every observation returns a `world_version`. Mutating actions require `expected_world_version`; if the environment changes mid-plan, `stale_precondition` triggers `Planner.revise()` and re-observation rather than blind retries.
- **Dynamic Risk Policy & HITL Approval:** `RiskPolicy` reads `configs/risk_policy.json` dynamically. High/critical actions (`rollback_deployment`, `shift_traffic`, `failover_database`) are gated by `ApprovalGateway` in Python—the model cannot self-approve.
- **Failure-Class-Aware Recovery (`ReplanPolicy` & `RetryPolicy`):** Distinguishes transient provider errors (bounded exponential backoff on HTTP 429/5xx), malformed arguments (corrective observation), stale world state / approval denials / failed verification (grounded plan revision), and permanent errors (safe abort).
- **Loop Guard:** Canonical SHA-256 action fingerprinting (`LoopGuard`) detects repeated identical or semantically equivalent actions and blocks infinite thrashing.
- **Verifiable Stopping Invariant:** Natural-language claims never close an incident. `close_incident` is blocked at the Python validation boundary unless `verify_recovery` has returned `criteria_met=true` after the latest mutation and its `evidence_id` is cited.
- **Structured JSONL Observability & Offline Testability:** Every run emits a complete JSONL trace to `traces/`. A `ScriptedModelClient` enables deterministic adversarial unit testing without consuming API quota.

## Quickstart

### 1. Local Setup

```bash
git clone https://github.com/SohailAfridi98/incidentzero.git
cd incidentzero
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Add your GROQ_API_KEY (never commit .env)
```

### 2. Run Offline Test Suite (No API Key Required)

```bash
pytest -q tests/public
python scripts/check_banned_imports.py
```

### 3. Run Live Incident Simulation (Groq)

```bash
# Using Google Gemini (default)
python -m incidentzero.cli run --student-id prod-sim-01 --scenario public-a --provider gemini --model gemini-2.5-flash

# Or using Groq
python -m incidentzero.cli run --student-id prod-sim-01 --scenario public-a --provider groq --model openai/gpt-oss-20b
```

### 4. Run on Google Colab

Open `IncidentZero_Colab.ipynb` in Google Colab, add `GROQ_API_KEY` to Colab Secrets, and run all cells to execute the test suite, run live incident simulations, and inspect the JSONL execution traces.

## Project Structure

```text
incidentzero/
├── configs/                 # Runtime limits, risk policy, and service topology configs
├── docs/
│   ├── DESIGN_DOC.md        # Technical architecture, failure taxonomy, and invariants
│   ├── ARCHITECTURE.md      # Component overview
│   └── CONTRACTS.md         # Public interface contracts
├── incidentzero/
│   ├── agent/               # Controller, planner, policies, retry recovery, state, prompts
│   ├── approval/            # Human-in-the-loop approval gateway
│   ├── domain/              # Core dataclasses (AgentPlan, ToolCall, ModelReply, AgentOutcome)
│   ├── environment/         # Deterministic microservice incident simulator
│   ├── model/               # Groq client adapter & offline ScriptedModelClient
│   ├── telemetry/           # BudgetManager & JSONL TraceRecorder
│   ├── tools/               # JSON-schema tool definitions & ToolRegistry boundary
│   └── cli.py               # CLI entry point
├── scripts/                 # Scenario generator, integrity & import checks
├── tests/public/            # Infrastructure, contract, and adversarial failure-mode tests
└── IncidentZero_Colab.ipynb # Google Colab runner & trace inspector
```

## License

MIT License — see [LICENSE](LICENSE).
