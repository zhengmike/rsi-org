from __future__ import annotations

from typing import Any
import pytest

from rsi_org.agents import (
    CallableModelAdapter,
    DriverAgent,
    EvaluatorAgent,
    SemanticGovernor,
)
from rsi_org.models import (
    Constitution,
    Reversibility,
    VerdictOutcome,
    WorkOrder,
)


def test_driver_returns_idle_wait_signal_without_busywork_when_awaiting_slow_signals() -> None:
    def busywork_llm(role: str, sys_p: str, usr_p: str) -> tuple[dict[str, Any], int]:
        return (
            {
                "kind": "WORK_ORDER",
                "work_order": {
                    "order_id": "ORD-BUSY",
                    "task_category": "ui_polish",
                    "reversibility": "REVERSIBLE",
                    "allowed_globs": ["src/**"],
                    "excluded_globs": [],
                    "expected_state": "tweak button padding",
                    "yardstick_items": ["ui"],
                    "purpose_rationale": "just keeping busy",
                },
            },
            120,
        )

    driver = DriverAgent(CallableModelAdapter("test-m1", busywork_llm))
    resp, tok = driver.propose(
        project_id="beta-agent",
        purpose_yaml="From conversations to outcomes",
        yardstick_yaml="v1",
        playbook_md="playbook",
        state_blob="waiting for TestFlight",
        signals_blob="",
        awaiting_slow_signals_only=True,
    )
    assert tok == 120
    assert resp.kind == "IDLE_WAIT_SIGNAL"
    assert resp.work_order is None

    # Incomplete 言/意/故 WorkOrder must raise ValueError when normal propose runs
    def missing_rationale_llm(role: str, sys_p: str, usr_p: str) -> tuple[dict[str, Any], int]:
        return (
            {
                "kind": "WORK_ORDER",
                "work_order": {
                    "order_id": "ORD-BAD",
                    "task_category": "feature",
                    "reversibility": "REVERSIBLE",
                    "allowed_globs": ["src/**"],
                    "excluded_globs": [],
                    "expected_state": "something",
                    "yardstick_items": ["m1"],
                    "purpose_rationale": "",
                },
            },
            50,
        )

    bad_driver = DriverAgent(CallableModelAdapter("test-m1", missing_rationale_llm))
    with pytest.raises(ValueError):
        bad_driver.propose("beta-agent", "p", "y", "pb", "st", "sig", awaiting_slow_signals_only=False)


def test_driver_supports_mohism_dissent_report() -> None:
    def dissent_llm(role: str, sys_p: str, usr_p: str) -> tuple[dict[str, Any], int]:
        return (
            {
                "kind": "DISSENT_REPORT",
                "dissent_summary": "当前标尺要求硬压55秒导致深度访谈逻辑断裂，损害终极目的",
            },
            80,
        )

    driver = DriverAgent(CallableModelAdapter("test-m1", dissent_llm))
    resp, _ = driver.propose("alpha-pipeline", "p", "y", "pb", "st", "sig")
    assert resp.kind == "DISSENT_REPORT"
    assert "终极目的" in resp.dissent_summary


def test_evaluator_short_circuits_to_out_of_scope_on_diff_violations() -> None:
    called = False

    def never_called(role: str, sys_p: str, usr_p: str) -> tuple[dict[str, Any], int]:
        nonlocal called
        called = True
        return ({}, 999)

    ev = EvaluatorAgent(CallableModelAdapter("test-m1", never_called))
    order = WorkOrder(
        order_id="ORD-1",
        project_id="beta-agent",
        task_category="code_fix",
        reversibility=Reversibility.REVERSIBLE,
        allowed_globs=["src/**"],
        excluded_globs=["ops/**"],
        expected_state="fix parser",
        yardstick_items=["acc"],
        purpose_rationale="accurate tasks",
    )
    verdict, tok = ev.evaluate(order, diff_violations=["ops/deploy.sh"], fast_signals_blob="ok", min_samples_required=5)
    assert called is False
    assert tok == 0
    assert verdict.outcome == VerdictOutcome.OUT_OF_SCOPE


def test_evaluator_enforces_insufficient_evidence_when_below_min_samples() -> None:
    def overconfident_llm(role: str, sys_p: str, usr_p: str) -> tuple[dict[str, Any], int]:
        return (
            {
                "outcome": "PASS",
                "evidence_uri": "logs/run1.json",
                "sample_count": 3,
                "confidence": 0.95,
                "falsification_condition": "T+7d share_rate < 1.5%",
            },
            100,
        )

    ev = EvaluatorAgent(CallableModelAdapter("test-m1", overconfident_llm))
    order = WorkOrder(
        order_id="ORD-2",
        project_id="alpha-pipeline",
        task_category="topic_rule",
        reversibility=Reversibility.REVERSIBLE,
        allowed_globs=["rules/**"],
        excluded_globs=[],
        expected_state="filter topics",
        yardstick_items=["share_rate"],
        purpose_rationale="anchor founder trust",
    )
    verdict, tok = ev.evaluate(order, diff_violations=[], fast_signals_blob="ok", min_samples_required=10)
    assert tok == 100
    assert verdict.outcome == VerdictOutcome.INSUFFICIENT_EVIDENCE
    assert verdict.sample_count == 3
    assert verdict.min_samples_required == 10


def test_semantic_governor_blocks_grey_zone_clickbait() -> None:
    def gov_llm(role: str, sys_p: str, usr_p: str) -> tuple[dict[str, Any], int]:
        return ({"allowed": False, "reason": "诱导群聊转发违背克制原则与终极目的"}, 60)

    gov = SemanticGovernor(CallableModelAdapter("test-m1", gov_llm))
    const = Constitution("alpha-pipeline", 10000, 2000, 10, 60, rationales={"C1": "不刷泛娱乐流量"})
    allowed, reason, tok = gov.audit_proposal(const, "硬核决策信任锚点", "结尾强迫用户群聊转发！")
    assert allowed is False
    assert "终极目的" in reason
    assert tok == 60
