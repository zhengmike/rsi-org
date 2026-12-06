from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal


class AutonomyTier(str, Enum):
    SUGGEST_ONLY = "SUGGEST_ONLY"
    REQUIRE_APPROVAL = "REQUIRE_APPROVAL"
    TIMED_VETO = "TIMED_VETO"
    AUTO_SILENT = "AUTO_SILENT"


class Reversibility(str, Enum):
    REVERSIBLE = "REVERSIBLE"
    COMPENSATABLE = "COMPENSATABLE"
    IRREVERSIBLE = "IRREVERSIBLE"


class VerdictOutcome(str, Enum):
    PASS = "PASS"
    FAIL_ROLLBACK = "FAIL_ROLLBACK"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class EnvelopeKind(str, Enum):
    DIGEST = "DIGEST"
    GATE_APPROVAL = "GATE_APPROVAL"
    PURPOSE_COEVOLVE = "PURPOSE_COEVOLVE"
    INCIDENT_REPAIR = "INCIDENT_REPAIR"


class ShadowOutcome(str, Enum):
    WIN = "WIN"
    TIE_NO_GAIN = "TIE_NO_GAIN"
    LOSS_REGRESSION = "LOSS_REGRESSION"
    LOSS_HARDCODED_FIXTURE = "LOSS_HARDCODED_FIXTURE"
    LOSS_BLIND_EVAL = "LOSS_BLIND_EVAL"


class GenotypeCohortStatus(str, Enum):
    PENDING_COHORT = "PENDING_COHORT"
    VERIFIED_BETTER = "VERIFIED_BETTER"
    FALSIFIED_REVERTED = "FALSIFIED_REVERTED"
    REVERT_CONFLICT = "REVERT_CONFLICT"


@dataclass
class NorthStarStage:
    stage_id: str
    description: str
    metric_key: str
    threshold: float
    window_size: int = 10
    min_hits: int = 5


@dataclass
class Constitution:
    project_id: str
    max_daily_tokens: int
    max_round_tokens: int
    max_daily_invocations: int
    max_task_seconds: int
    allowed_paths: list[str] = field(default_factory=list)
    allowed_domains: list[str] = field(default_factory=list)
    preauthorized_actions: dict[str, int] = field(default_factory=dict)
    gated_action_names: list[str] = field(default_factory=list)
    rationales: dict[str, str] = field(default_factory=dict)


@dataclass
class WorkOrder:
    order_id: str
    project_id: str
    task_category: str
    reversibility: Reversibility
    allowed_globs: list[str]
    excluded_globs: list[str]
    expected_state: str
    yardstick_items: list[str]
    purpose_rationale: str
    conflict_priority: str = "safety_first"
    module_key: str = "default"
    yardstick_version: str = "current"
    is_canary: bool = False
    target_node_id: str | None = None


@dataclass
class ShadowVerdict:
    order_id: str
    target_node_id: str
    base_sha: str
    cand_sha: str
    outcome: ShadowOutcome
    fixture_results: list[dict[str, Any]] = field(default_factory=list)
    forward_winner: str = "tie"
    swapped_winner: str = "tie"
    reason: str = ""


@dataclass
class FourColumnVerdict:
    order_id: str
    outcome: VerdictOutcome
    evidence_uri: str
    sample_count: int
    min_samples_required: int
    confidence: float
    falsification_condition: str
    slow_signal_maturity_hours: int = 72
    reasoning_collapsed: str = ""


@dataclass
class RepairCard:
    incident_id: str
    project_id: str
    task_category: str
    what_happened: str
    impact_scope: str
    root_cause_kind: Literal["context_gap", "capability_limit", "system_design"]
    rollback_ref: str
    old_tier: AutonomyTier
    new_tier: AutonomyTier


@dataclass
class AdvisoryEnvelope:
    correlation_id: str
    project_id: str
    kind: EnvelopeKind
    headline: str
    bullets: list[str]
    decision_options: list[str] = field(default_factory=list)
    default_option: str | None = None
    step_phase: Literal["single", "step1_intuition", "step2_proposal"] = "single"
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class AdvisorReply:
    correlation_id: str
    selected_option: str
    comment: str = ""
    review_seconds: float = 0.0
    replied_at: float = 0.0
