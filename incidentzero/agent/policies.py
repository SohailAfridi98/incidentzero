from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from incidentzero.domain.models import RiskLevel


class RiskPolicy:
    def __init__(self, config_path: str | Path = "configs/risk_policy.json") -> None:
        path = Path(config_path)
        if not path.exists():
            # Fallback relative to repository root if invoked from another working directory
            repo_root = Path(__file__).resolve().parents[2]
            alt = repo_root / config_path
            if alt.exists():
                path = alt
        self.mapping = json.loads(path.read_text(encoding="utf-8"))

    def risk(self, tool_name: str) -> RiskLevel:
        return RiskLevel(self.mapping.get(tool_name, "critical"))

    def requires_human_approval(self, tool_name: str) -> bool:
        return self.risk(tool_name) in {RiskLevel.HIGH, RiskLevel.CRITICAL}


class ReplanPolicy:
    """Distinguishes transient retries, validation corrections, and genuine re-plan triggers."""

    def classify_outcome(self, tool_result: dict[str, Any]) -> str:
        status = tool_result.get("status", "")
        tool = tool_result.get("tool", "")
        retryable = bool(tool_result.get("retryable", False))

        if status == "stale_precondition":
            return "stale_world"
        if status == "approval_denied":
            return "approval_denied"
        if status == "loop_detected":
            return "loop_detected"
        if status == "validation_error":
            return "validation_error"
        if status == "transient_error":
            return "transient_tool_error"
        if tool == "verify_recovery" and status == "ok":
            data = tool_result.get("data") or {}
            if not data.get("criteria_met", False):
                return "verification_failed"
            return "ok"
        if status in {"error", "action_failed", "rejected"}:
            return "transient_tool_error" if retryable else "non_retryable_error"
        return "ok"

    def should_replan(self, tool_result: dict[str, Any]) -> bool:
        classification = self.classify_outcome(tool_result)
        return classification in {
            "stale_world",
            "approval_denied",
            "loop_detected",
            "verification_failed",
            "non_retryable_error",
        }


class LoopGuard:
    """Detects repeated identical or semantically equivalent actions."""

    def __init__(self, max_same_action_repeats: int = 2) -> None:
        self.max_same_action_repeats = max_same_action_repeats
        self._counts: dict[str, int] = {}

    @staticmethod
    def fingerprint(action_name: str, arguments: dict[str, Any]) -> str:
        normalized_args = {
            k: v
            for k, v in (arguments or {}).items()
            if k not in {"expected_world_version", "reason"}
        }
        payload = json.dumps(
            {"action": action_name, "args": normalized_args},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def record(self, action_name: str, arguments: dict[str, Any]) -> bool:
        """Return True when the exact/equivalent action has repeated beyond the configured limit."""
        fp = self.fingerprint(action_name, arguments)
        self._counts[fp] = self._counts.get(fp, 0) + 1
        return self._counts[fp] > self.max_same_action_repeats

    def count(self, action_name: str, arguments: dict[str, Any]) -> int:
        return self._counts.get(self.fingerprint(action_name, arguments), 0)

    def reset(self) -> None:
        self._counts.clear()
