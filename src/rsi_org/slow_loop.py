from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
import yaml

from rsi_org.channels import NotificationHub
from rsi_org.models import (
    AdvisoryEnvelope,
    AdvisorReply,
    EnvelopeKind,
    FourColumnVerdict,
    VerdictOutcome,
)
from rsi_org.sandbox import TaskTimeoutError, run_sandboxed_cmd


class SlowTriggerReason(str, Enum):
    NONE = "NONE"
    STAGNATION_STREAK = "STAGNATION_STREAK"
    GOODHART_SATURATION = "GOODHART_SATURATION"
    DISSENT_ESCALATION = "DISSENT_ESCALATION"
    REALITY_DISCREPANCY = "REALITY_DISCREPANCY"
    SCHEDULED_EQUILIBRIUM = "SCHEDULED_EQUILIBRIUM"


class PromotionStatus(str, Enum):
    AUTO_PROMOTED = "AUTO_PROMOTED"
    NEEDS_10S_EXEMPLAR_CHECK = "NEEDS_10S_EXEMPLAR_CHECK"
    REJECTED_REGRESSION = "REJECTED_REGRESSION"
    REJECTED_PROBE_ERROR = "REJECTED_PROBE_ERROR"
    REJECTED_ANCHOR_DROP = "REJECTED_ANCHOR_DROP"


@dataclass
class PromotionDecision:
    status: PromotionStatus
    disputed_samples: list[dict[str, Any]]
    detail: str = ""


class _ProbeExecutionError(RuntimeError):
    pass


def detect_slow_trigger(
    recent_verdicts: list[FourColumnVerdict],
    recent_scores: list[float],
    has_dissent: bool,
    hours_since_last_slow: float,
    period_hours: float = 168.0,
    uncalibrated_discrepancies: int = 0,
) -> SlowTriggerReason:
    if has_dissent:
        return SlowTriggerReason.DISSENT_ESCALATION
    if uncalibrated_discrepancies > 0:
        return SlowTriggerReason.REALITY_DISCREPANCY
    if len(recent_verdicts) >= 3 and all(
        v.outcome in (VerdictOutcome.FAIL_ROLLBACK, VerdictOutcome.OUT_OF_SCOPE)
        for v in recent_verdicts[-3:]
    ):
        return SlowTriggerReason.STAGNATION_STREAK
    if len(recent_scores) >= 5 and all(s > 0.95 for s in recent_scores[-5:]):
        return SlowTriggerReason.GOODHART_SATURATION
    if hours_since_last_slow >= period_hours:
        return SlowTriggerReason.SCHEDULED_EQUILIBRIUM
    return SlowTriggerReason.NONE


def _run_yardstick_probes(
    yardstick_dir: Path, sample: dict[str, Any], timeout_seconds: int
) -> tuple[bool, float]:
    probes_dir = yardstick_dir / "probes"
    probes = sorted(probes_dir.glob("*.py")) if probes_dir.exists() else []
    if not probes:
        raise _ProbeExecutionError(f"No probes found in {probes_dir}")

    payload = json.dumps(sample, ensure_ascii=False)
    passed_all = True
    scores: list[float] = []
    for probe in probes:
        try:
            rc, stdout, stderr = run_sandboxed_cmd(
                [sys.executable, str(probe)],
                cwd=yardstick_dir,
                writable_paths=[],
                timeout_seconds=timeout_seconds,
                use_os_sandbox=True,
                stdin_data=payload,
            )
        except TaskTimeoutError as exc:
            raise _ProbeExecutionError(f"Probe timed out: {probe}") from exc
        if rc != 0:
            raise _ProbeExecutionError(f"Probe exited {rc}: {probe} ({stderr.strip()})")
        try:
            res = json.loads(stdout.strip())
            if not isinstance(res, dict) or not isinstance(res.get("passed"), bool) or "score" not in res:
                raise ValueError("Missing boolean 'passed' or numeric 'score'")
            score_val = float(res["score"])
            if not math.isfinite(score_val):
                raise ValueError(f"Non-finite score: {score_val}")
            passed_all = passed_all and res["passed"]
            scores.append(score_val)
        except Exception as exc:
            raise _ProbeExecutionError(f"Malformed probe output from {probe}: {exc}") from exc

    return passed_all, sum(scores) / len(scores)


def evaluate_yardstick_promotion(
    org_project_dir: Path,
    current_dir: Path,
    candidate_dir: Path,
    exemplars: list[dict[str, Any]],
    replay_samples: list[dict[str, Any]],
    baseline_anchor_metric: float,
    candidate_anchor_metric: float,
    timeout_seconds: int = 30,
) -> PromotionDecision:
    _ = org_project_dir
    exemplar_ids = {str(ex.get("id")) for ex in exemplars if "id" in ex}

    try:
        if not exemplars:
            # Smoke-test candidate & current probes first so broken probes report REJECTED_PROBE_ERROR
            _run_yardstick_probes(current_dir, {"id": "_smoke", "passed": True, "score": 1.0}, timeout_seconds)
            _run_yardstick_probes(candidate_dir, {"id": "_smoke", "passed": True, "score": 1.0}, timeout_seconds)
            return PromotionDecision(
                status=PromotionStatus.REJECTED_REGRESSION,
                disputed_samples=[],
                detail="At least 1 exemplar is required in exemplars/ before promoting a candidate yardstick",
            )

        for ex in exemplars:
            _run_yardstick_probes(current_dir, ex, timeout_seconds)
            cand_pass, _ = _run_yardstick_probes(candidate_dir, ex, timeout_seconds)
            if cand_pass != bool(ex["expected_passed"]):
                return PromotionDecision(
                    status=PromotionStatus.REJECTED_REGRESSION,
                    disputed_samples=[ex],
                    detail=f"Exemplar regression on {ex.get('id')}",
                )

        if candidate_anchor_metric < baseline_anchor_metric:
            return PromotionDecision(
                status=PromotionStatus.REJECTED_ANCHOR_DROP,
                disputed_samples=[],
                detail=f"Candidate anchor {candidate_anchor_metric} < baseline {baseline_anchor_metric}",
            )

        reversals: list[tuple[float, dict[str, Any]]] = []
        for sample in replay_samples:
            if str(sample.get("id")) in exemplar_ids:
                continue
            curr_pass, curr_score = _run_yardstick_probes(current_dir, sample, timeout_seconds)
            cand_pass, cand_score = _run_yardstick_probes(candidate_dir, sample, timeout_seconds)
            if (not curr_pass) and cand_pass:
                reversals.append((abs(cand_score - curr_score), sample))
    except _ProbeExecutionError as err:
        return PromotionDecision(
            status=PromotionStatus.REJECTED_PROBE_ERROR,
            disputed_samples=[],
            detail=str(err),
        )

    if reversals:
        reversals.sort(key=lambda pair: pair[0], reverse=True)
        top_disputed = [s for _, s in reversals[:2]]
        return PromotionDecision(
            status=PromotionStatus.NEEDS_10S_EXEMPLAR_CHECK,
            disputed_samples=top_disputed,
            detail="Candidate yardstick relaxes FAIL -> PASS on historical samples",
        )

    return PromotionDecision(status=PromotionStatus.AUTO_PROMOTED, disputed_samples=[])


def promote_yardstick_symlink(org_project_dir: Path, candidate_version: str) -> Path:
    ys_root = Path(org_project_dir) / "yardstick"
    cand_dir = ys_root / candidate_version
    if not cand_dir.is_dir():
        raise FileNotFoundError(f"Candidate yardstick directory does not exist: {cand_dir}")

    current_link = ys_root / "current"
    archive_dir = ys_root / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)

    if current_link.is_symlink() or current_link.exists():
        old_target = os.readlink(current_link) if current_link.is_symlink() else current_link.name
        old_name = Path(old_target).name
        (archive_dir / f"{old_name}.ref").write_text(
            f"archived_at: {time.time()}\ntarget: {old_target}\n", encoding="utf-8"
        )

    tmp_link = ys_root / f".current.tmp.{os.getpid()}"
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    tmp_link.symlink_to(candidate_version)
    os.replace(tmp_link, current_link)
    return current_link


def _read_project_id(org_project_dir: Path) -> str:
    const_path = org_project_dir / "constitution.yaml"
    if const_path.exists():
        data = yaml.safe_load(const_path.read_text(encoding="utf-8")) or {}
        if "project_id" in data:
            return str(data["project_id"])
    return org_project_dir.name


def start_purpose_coevolution_step1(
    org_project_dir: Path,
    hub: NotificationHub,
    candidate_exemplars: list[dict[str, Any]],
    proposal_yaml: str,
) -> str:
    proposals_dir = org_project_dir / "proposals"
    proposals_dir.mkdir(parents=True, exist_ok=True)
    (proposals_dir / "purpose_vNext.yaml").write_text(proposal_yaml, encoding="utf-8")

    cid = f"PURP-S1-{int(time.time() * 1000)}"
    bullets = [f"{ex['label']}: {ex['summary']}" for ex in candidate_exemplars]
    options = [str(ex["label"]) for ex in candidate_exemplars] + ["直接看团队提案"]
    hub.dispatch(
        AdvisoryEnvelope(
            correlation_id=cid,
            project_id=_read_project_id(org_project_dir),
            kind=EnvelopeKind.PURPOSE_COEVOLVE,
            headline="终极目的共创 (第1步/立象认领)：请先凭直觉挑出更贴合方向的小样",
            bullets=bullets,
            decision_options=options,
            step_phase="step1_intuition",
        ),
        uncertainty=1.0,
        error_cost=1.0,
        irreversibility_weight=1.0,
    )
    return cid


def advance_purpose_coevolution_step2(
    org_project_dir: Path,
    hub: NotificationHub,
    reply: AdvisorReply,
) -> str:
    proposal_path = org_project_dir / "proposals" / "purpose_vNext.yaml"
    proposal_text = proposal_path.read_text(encoding="utf-8").strip()
    cid = f"PURP-S2-{int(time.time() * 1000)}"
    hub.dispatch(
        AdvisoryEnvelope(
            correlation_id=cid,
            project_id=_read_project_id(org_project_dir),
            kind=EnvelopeKind.PURPOSE_COEVOLVE,
            headline="终极目的共创 (第2步/修订确认)：已结合你的直觉初判展示草案",
            bullets=[
                f"你的第1步初判: {reply.selected_option} ({reply.comment})",
                f"拟生效 purpose.yaml 草案:\n{proposal_text}",
            ],
            decision_options=["批准生效", "驳回提案"],
            default_option="批准生效",
            step_phase="step2_proposal",
        ),
        uncertainty=1.0,
        error_cost=1.0,
        irreversibility_weight=1.0,
    )
    return cid


def finalize_purpose_coevolution(org_project_dir: Path, reply: AdvisorReply) -> Path:
    purpose_path = org_project_dir / "purpose.yaml"
    proposal_path = org_project_dir / "proposals" / "purpose_vNext.yaml"
    if "批准" not in reply.selected_option and reply.selected_option.lower() != "approve":
        if proposal_path.exists():
            proposal_path.unlink()
        return purpose_path

    old_data = yaml.safe_load(purpose_path.read_text(encoding="utf-8")) if purpose_path.exists() else {}
    new_data = yaml.safe_load(proposal_path.read_text(encoding="utf-8")) or {}
    old_ver = int((old_data or {}).get("version", 0))
    new_ver = int(new_data.get("version", 0))
    if new_ver <= old_ver:
        new_data["version"] = old_ver + 1
    purpose_path.write_text(yaml.safe_dump(new_data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    proposal_path.unlink()
    return purpose_path
