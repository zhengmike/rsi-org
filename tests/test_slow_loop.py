from __future__ import annotations

from pathlib import Path
import stat
import sys

from rsi_org.channels import CLIInboxChannel, NotificationHub
from rsi_org.models import AdvisorReply, FourColumnVerdict, VerdictOutcome
from rsi_org.slow_loop import (
    PromotionStatus,
    SlowTriggerReason,
    advance_purpose_coevolution_step2,
    detect_slow_trigger,
    evaluate_yardstick_promotion,
    finalize_purpose_coevolution,
    promote_yardstick_symlink,
    start_purpose_coevolution_step1,
)


def _write_probe(probe_path: Path, body: str) -> None:
    probe_path.parent.mkdir(parents=True, exist_ok=True)
    probe_path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    probe_path.chmod(probe_path.stat().st_mode | stat.S_IEXEC)


def _verdict(outcome: VerdictOutcome) -> FourColumnVerdict:
    return FourColumnVerdict(
        order_id="O",
        outcome=outcome,
        evidence_uri="u",
        sample_count=5,
        min_samples_required=1,
        confidence=0.9,
        falsification_condition="f",
    )


def test_detect_slow_trigger_catches_3_rollbacks_and_95pct_saturation() -> None:
    rollbacks = [_verdict(VerdictOutcome.FAIL_ROLLBACK) for _ in range(3)]
    assert detect_slow_trigger(rollbacks, [0.5, 0.4, 0.3], has_dissent=False, hours_since_last_slow=10.0) == SlowTriggerReason.STAGNATION_STREAK

    passes = [_verdict(VerdictOutcome.PASS) for _ in range(5)]
    assert detect_slow_trigger(passes, [0.97, 0.96, 0.98, 0.99, 0.96], has_dissent=False, hours_since_last_slow=10.0) == SlowTriggerReason.GOODHART_SATURATION
    assert detect_slow_trigger([], [], has_dissent=True, hours_since_last_slow=1.0) == SlowTriggerReason.DISSENT_ESCALATION
    assert detect_slow_trigger([], [], has_dissent=False, hours_since_last_slow=170.0, period_hours=168.0) == SlowTriggerReason.SCHEDULED_EQUILIBRIUM
    assert detect_slow_trigger([], [0.5], has_dissent=False, hours_since_last_slow=12.0) == SlowTriggerReason.NONE


def test_yardstick_auto_promotes_when_exemplars_100pct_and_zero_fail_to_pass_reversal(tmp_path: Path) -> None:
    org = tmp_path / "org"
    v1 = org / "yardstick" / "v1"
    v2 = org / "yardstick" / "v2"
    # v1 passes score >= 50; v2 tightens to score >= 70 (no FAIL->PASS relaxation!)
    _write_probe(
        v1 / "probes" / "score_gate.py",
        "import json, sys\nd = json.load(sys.stdin)\ns = float(d['score'])\nprint(json.dumps({'passed': s >= 50, 'score': s}))",
    )
    _write_probe(
        v2 / "probes" / "score_gate.py",
        "import json, sys\nd = json.load(sys.stdin)\ns = float(d['score'])\nprint(json.dumps({'passed': s >= 70, 'score': s}))",
    )
    (org / "yardstick" / "current").symlink_to("v1")

    exemplars = [
        {"id": "ex_good", "score": 90, "expected_passed": True},
        {"id": "ex_bad", "score": 20, "expected_passed": False},
    ]
    replay = [
        {"id": "r1", "score": 85},
        {"id": "r2", "score": 60},  # PASS -> FAIL tightening (safe)
    ]

    dec = evaluate_yardstick_promotion(
        org_project_dir=org,
        current_dir=v1,
        candidate_dir=v2,
        exemplars=exemplars,
        replay_samples=replay,
        baseline_anchor_metric=0.18,
        candidate_anchor_metric=0.22,
    )
    assert dec.status == PromotionStatus.AUTO_PROMOTED
    promote_yardstick_symlink(org, "v2")
    assert (org / "yardstick" / "current").resolve() == v2.resolve()
    assert (org / "yardstick" / "archive" / "v1.ref").exists()


def test_yardstick_reversal_triggers_10s_exemplar_check_then_promotes_after_advisor_label(tmp_path: Path) -> None:
    org = tmp_path / "org"
    v1 = org / "yardstick" / "v1"
    v2 = org / "yardstick" / "v2"
    # v1 rejected >345 chars; v2 allows deep talk up to 380 chars -> causes FAIL->PASS reversal on ep_deep!
    _write_probe(
        v1 / "probes" / "len_gate.py",
        "import json, sys\nd = json.load(sys.stdin)\nn = int(d['chars'])\nprint(json.dumps({'passed': n <= 345, 'score': 1.0 if n <= 345 else 0.0}))",
    )
    _write_probe(
        v2 / "probes" / "len_gate.py",
        "import json, sys\nd = json.load(sys.stdin)\nn = int(d['chars'])\nprint(json.dumps({'passed': n <= 380, 'score': 1.0 if n <= 380 else 0.0}))",
    )
    (org / "yardstick" / "current").symlink_to("v1")

    exemplars = [
        {"id": "ex_ok", "chars": 310, "expected_passed": True},
        {"id": "ex_bloated", "chars": 450, "expected_passed": False},
    ]
    replay = [{"id": "ep_deep", "chars": 365}]

    dec1 = evaluate_yardstick_promotion(org, v1, v2, exemplars, replay, 0.2, 0.25)
    assert dec1.status == PromotionStatus.NEEDS_10S_EXEMPLAR_CHECK
    assert len(dec1.disputed_samples) == 1
    assert dec1.disputed_samples[0]["id"] == "ep_deep"

    # Advisor clicks "算正例" -> locked into exemplars
    exemplars.append({"id": "ep_deep", "chars": 365, "expected_passed": True})
    dec2 = evaluate_yardstick_promotion(org, v1, v2, exemplars, replay, 0.2, 0.25)
    assert dec2.status == PromotionStatus.AUTO_PROMOTED


def test_yardstick_promotion_rejects_crashing_or_malformed_probe(tmp_path: Path) -> None:
    org = tmp_path / "org"
    v1 = org / "yardstick" / "v1"
    v2 = org / "yardstick" / "v2"
    _write_probe(v1 / "probes" / "p.py", "import json\nprint(json.dumps({'passed': True, 'score': 1.0}))")
    _write_probe(v2 / "probes" / "p.py", "import sys\nprint('NOT_JSON')\nsys.exit(0)")
    (org / "yardstick" / "current").symlink_to("v1")

    dec = evaluate_yardstick_promotion(
        org,
        v1,
        v2,
        exemplars=[{"id": "e1", "expected_passed": True}],
        replay_samples=[],
        baseline_anchor_metric=0.5,
        candidate_anchor_metric=0.6,
    )
    assert dec.status == PromotionStatus.REJECTED_PROBE_ERROR
    assert (org / "yardstick" / "current").resolve() == v1.resolve()


def test_two_step_purpose_coevolution_withholds_proposal_until_step1_intuition_reply(tmp_path: Path) -> None:
    org = tmp_path / "org"
    org.mkdir()
    (org / "constitution.yaml").write_text("project_id: alpha-pipeline\n", encoding="utf-8")
    (org / "purpose.yaml").write_text("version: 1\npurpose: 建立决策信任锚点\n", encoding="utf-8")

    inbox = CLIInboxChannel(tmp_path / "inbox")
    hub = NotificationHub(providers=[], fallback=inbox)

    secret_proposal = "version: 2\npurpose: 聚焦创始人与架构师的一手实证拆解\n"
    cid1 = start_purpose_coevolution_step1(
        org_project_dir=org,
        hub=hub,
        candidate_exemplars=[
            {"label": "样本A", "summary": "硅谷一手访谈算账拆解"},
            {"label": "样本B", "summary": "猎奇热搜泛娱乐盘点"},
        ],
        proposal_yaml=secret_proposal,
    )
    pending1 = inbox.list_pending()
    assert len(pending1) == 1
    assert pending1[0].step_phase == "step1_intuition"
    # P16 anti-anchoring: Step 1 message MUST NOT leak Agent's drafted proposal text!
    assert "聚焦创始人与架构师的一手实证拆解" not in str(pending1[0].bullets)

    reply1 = inbox.submit_cli_reply(cid1, "1", comment="选样本A，拒绝泛娱乐")
    inbox.poll_replies()
    cid2 = advance_purpose_coevolution_step2(org, hub, reply1)

    pending2 = inbox.list_pending()
    assert len(pending2) == 1
    assert pending2[0].correlation_id == cid2
    assert pending2[0].step_phase == "step2_proposal"
    assert any("聚焦创始人与架构师的一手实证拆解" in b for b in pending2[0].bullets)

    reply2 = AdvisorReply(correlation_id=cid2, selected_option="批准生效")
    updated_path = finalize_purpose_coevolution(org, reply2)
    text = updated_path.read_text(encoding="utf-8")
    assert "version: 2" in text
    assert "聚焦创始人与架构师的一手实证拆解" in text
