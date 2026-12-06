from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
import math
from pathlib import Path
import random
import shlex
import subprocess
import time
from typing import Any, Callable
import yaml

from rsi_org.agents import DriverAgent, EvaluatorAgent, SemanticGovernor
from rsi_org.channels import NotificationHub
from rsi_org.constitution import (
    BudgetExceededError,
    load_and_verify_constitution,
    verify_workspace_allowed,
    wrap_untrusted_data,
)
from rsi_org.ledger import LedgerDB
from rsi_org.models import (
    AdvisoryEnvelope,
    AutonomyTier,
    EnvelopeKind,
    FourColumnVerdict,
    GenotypeCohortStatus,
    RepairCard,
    Reversibility,
    ShadowOutcome,
    ShadowVerdict,
    VerdictOutcome,
)
from rsi_org.sandbox import (
    AdapterSpec,
    TaskTimeoutError,
    check_work_order_scope,
    collect_git_touched_paths,
    ensure_isolated_worktree,
    run_fast_signals,
    run_sandboxed_cmd,
)
from rsi_org.selection import ShadowReplayRunner
from rsi_org.topology import PipelineTopology


class FastTickStatus(str, Enum):
    COMMITTED = "COMMITTED"
    ROLLED_BACK = "ROLLED_BACK"
    HELD_INSUFFICIENT_EVIDENCE = "HELD_INSUFFICIENT_EVIDENCE"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    IDLE_SLEEP = "IDLE_SLEEP"
    ESCALATED_DISSENT = "ESCALATED_DISSENT"
    HALTED_BUDGET = "HALTED_BUDGET"


@dataclass
class FastTickResult:
    status: FastTickStatus
    order_id: str | None = None
    verdict: FourColumnVerdict | None = None
    repair_card: RepairCard | None = None
    is_canary: bool = False


@dataclass
class NodeEvolutionResult:
    status: FastTickStatus
    order_id: str | None = None
    genotype_sha: str | None = None
    shadow_verdict: ShadowVerdict | None = None
    repair_card: RepairCard | None = None


def _is_slow_cycle_adapter(adapter: AdapterSpec) -> bool:
    return bool(adapter.slow_signals) and min(s.min_maturity_hours for s in adapter.slow_signals) >= 72


def _git_commit_org_if_dirty(org_project_dir: Path, message: str) -> None:
    if not (org_project_dir / ".git").exists():
        return
    subprocess.run(["git", "add", "driver", "evaluator", "exemplars"], cwd=org_project_dir, capture_output=True)
    diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=org_project_dir)
    if diff.returncode != 0:
        subprocess.run(["git", "commit", "-m", message], cwd=org_project_dir, capture_output=True)


def _reset_worktree_to(wt: Path, state_sha: str) -> None:
    subprocess.run(["git", "reset", "--hard", state_sha], cwd=wt, check=True, capture_output=True)
    subprocess.run(["git", "clean", "-fdx"], cwd=wt, check=True, capture_output=True)


def _run_slow_probes(adapter: AdapterSpec, cwd: Path, timeout_seconds: int = 30) -> str:
    chunks: list[str] = []
    for probe in adapter.slow_signals:
        rc, out, err = run_sandboxed_cmd(
            probe.cmd,
            cwd=cwd,
            writable_paths=[cwd],
            timeout_seconds=timeout_seconds,
            use_os_sandbox=True,
        )
        chunks.append(wrap_untrusted_data(f"slow:{probe.name}", f"exit_code={rc}\n{out}\n{err}".strip()))
    return "\n\n".join(chunks)


def reconcile_mature_slow_signals(
    org_project_dir: Path,
    worktree_path: Path,
    adapter: AdapterSpec,
    ledger: LedgerDB,
    hub: NotificationHub,
    evaluator_check_fn: Callable[[dict[str, Any], str], bool],
    now_ts: float | None = None,
) -> list[RepairCard]:
    now = time.time() if now_ts is None else now_ts
    matured = ledger.list_mature_slow_checks(adapter.project_id, now_ts=now)
    if not matured:
        return []

    slow_blob = _run_slow_probes(adapter, cwd=worktree_path)
    is_slow_cycle = _is_slow_cycle_adapter(adapter)
    repairs: list[RepairCard] = []

    for row in matured:
        order_id = str(row["order_id"])
        cat = str(row["task_category"])
        mod_key = str(row["module_key"])
        falsified = evaluator_check_fn(row, slow_blob)
        if not falsified:
            ledger.record_validated_sample(adapter.project_id, cat, mod_key, passed=True, now_ts=now)
            ledger.mark_slow_check_resolved(order_id, "VERIFIED")
            continue

        # Compute old_tier BEFORE inserting failure sample so downgrade drops exactly 1 tier
        old_tier = ledger.compute_autonomy_tier(
            adapter.project_id, cat, Reversibility.REVERSIBLE, slow_cycle=is_slow_cycle
        )
        ledger.record_validated_sample(adapter.project_id, cat, mod_key, passed=False, now_ts=now)
        new_tier = ledger.downgrade_on_incident(adapter.project_id, cat, old_tier)

        if bool(row["is_published_content"]):
            ex_dir = org_project_dir / "exemplars"
            ex_dir.mkdir(parents=True, exist_ok=True)
            anti_path = ex_dir / "anti_exemplars.jsonl"
            with anti_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "order_id": order_id,
                            "commit_sha": row["commit_sha"],
                            "falsification_condition": row["falsification_condition"],
                            "recorded_at": now,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            rollback_ref = "anti_exemplar_archived"
            ledger.mark_slow_check_resolved(order_id, "FALSIFIED_ARCHIVED")
        else:
            sha = str(row["commit_sha"])
            rollback_argv = [*shlex.split(adapter.rollback_cmd), sha]
            writable = [worktree_path]
            if (adapter.workspace_path / ".git").is_dir():
                writable.append(adapter.workspace_path / ".git")
            rc, _, _ = run_sandboxed_cmd(
                rollback_argv,
                cwd=worktree_path,
                writable_paths=writable,
                timeout_seconds=30,
                use_os_sandbox=False,
            )
            if rc != 0:
                subprocess.run(["git", "revert", "--abort"], cwd=worktree_path, capture_output=True)
                rollback_ref = f"revert_conflict:{sha}"
                ledger.mark_slow_check_resolved(order_id, "CONFLICT_ESCALATED")
            else:
                rollback_ref = f"reverted:{sha}"
                ledger.mark_slow_check_resolved(order_id, "REVERTED")

        card = RepairCard(
            incident_id=f"INC-{order_id}",
            project_id=adapter.project_id,
            task_category=cat,
            what_happened=f"Slow signal falsified {order_id}: {row['falsification_condition']}",
            impact_scope=mod_key,
            root_cause_kind="capability_limit",
            rollback_ref=rollback_ref,
            old_tier=old_tier,
            new_tier=new_tier,
        )
        repairs.append(card)
        hub.dispatch(
            AdvisoryEnvelope(
                correlation_id=card.incident_id,
                project_id=adapter.project_id,
                kind=EnvelopeKind.INCIDENT_REPAIR,
                headline=f"慢信号证伪修复卡: {order_id}",
                bullets=[
                    card.what_happened,
                    f"处理结果: {rollback_ref}",
                    f"自主等级: {old_tier.value} -> {new_tier.value}",
                ],
                decision_options=["知悉", "暂停项目"],
            )
        )

    _git_commit_org_if_dirty(org_project_dir, f"chore(slow-reconcile): record {len(repairs)} repairs")
    return repairs


def _dispatch_budget_halt(
    hub: NotificationHub, project_id: str, reason: str, order_id: str | None = None
) -> None:
    cid = f"BUDGET-{order_id or int(time.time())}"
    hub.dispatch(
        AdvisoryEnvelope(
            correlation_id=cid,
            project_id=project_id,
            kind=EnvelopeKind.INCIDENT_REPAIR,
            headline=f"预算或时长熔断告警: {project_id}",
            bullets=[reason],
            decision_options=["知悉", "暂停项目"],
        )
    )


def run_fast_tick(
    org_project_dir: Path,
    worktree_root: Path,
    adapter: AdapterSpec,
    ledger: LedgerDB,
    hub: NotificationHub,
    driver: DriverAgent,
    evaluator: EvaluatorAgent,
    semantic_governor: SemanticGovernor,
    expected_constitution_sha256: str | None = None,
    canary_ratio: float = 0.2,
    rng_seed: int | None = None,
) -> FastTickResult:
    constitution, _ = load_and_verify_constitution(
        org_project_dir / "constitution.yaml",
        expected_sha256=expected_constitution_sha256,
    )
    verify_workspace_allowed(constitution, adapter.workspace_path)

    ledger.reset_tiers_on_model_change(adapter.project_id, "driver", driver.model.model_id)
    ledger.reset_tiers_on_model_change(adapter.project_id, "evaluator", evaluator.model.model_id)
    ledger.reset_tiers_on_model_change(adapter.project_id, "governor", semantic_governor.model.model_id)

    wt = ensure_isolated_worktree(
        adapter.workspace_path,
        worktree_root / adapter.project_id,
        f"rsi/{adapter.project_id}",
    )

    purpose_yaml = (org_project_dir / "purpose.yaml").read_text(encoding="utf-8")
    playbook_path = org_project_dir / "driver" / "playbook.md"
    playbook_md = playbook_path.read_text(encoding="utf-8") if playbook_path.exists() else ""

    canary_dir = org_project_dir / "yardstick" / "canary"
    rng = random.Random(rng_seed)
    use_canary = (
        adapter.canary_mode == "quota_split"
        and canary_dir.exists()
        and rng.random() < canary_ratio
    )
    ys_target = canary_dir if use_canary else (org_project_dir / "yardstick" / "current")
    rubric_path = ys_target / "rubric.yaml"
    rubric_text = rubric_path.read_text(encoding="utf-8")
    rubric_data = yaml.safe_load(rubric_text) or {}
    min_samples_req = int(rubric_data.get("min_samples_required", 1))

    state_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=wt, text=True).strip()
    is_slow_cycle = _is_slow_cycle_adapter(adapter)
    awaiting_slow_only = is_slow_cycle and ledger.has_immature_slow_checks(adapter.project_id)

    try:
        pre_signals = run_fast_signals(adapter, cwd=wt, timeout_seconds=constitution.max_task_seconds)
    except TaskTimeoutError as exc:
        _dispatch_budget_halt(hub, adapter.project_id, str(exc))
        return FastTickResult(status=FastTickStatus.HALTED_BUDGET, is_canary=use_canary)

    driver_resp, d_tokens = driver.propose(
        project_id=adapter.project_id,
        purpose_yaml=purpose_yaml,
        yardstick_yaml=rubric_text,
        playbook_md=playbook_md,
        state_blob=f"head={state_sha}",
        signals_blob=pre_signals,
        awaiting_slow_signals_only=awaiting_slow_only,
    )
    try:
        ledger.check_and_record_budget(adapter.project_id, constitution, tokens_used=d_tokens)
    except BudgetExceededError as exc:
        _dispatch_budget_halt(hub, adapter.project_id, str(exc))
        return FastTickResult(status=FastTickStatus.HALTED_BUDGET, is_canary=use_canary)

    if driver_resp.kind == "IDLE_WAIT_SIGNAL":
        return FastTickResult(status=FastTickStatus.IDLE_SLEEP, is_canary=use_canary)

    if driver_resp.kind == "DISSENT_REPORT":
        hub.dispatch(
            AdvisoryEnvelope(
                correlation_id=f"DISSENT-{int(time.time())}",
                project_id=adapter.project_id,
                kind=EnvelopeKind.PURPOSE_COEVOLVE,
                headline="驱动者提交尚同规谏报告",
                bullets=[driver_resp.dissent_summary],
                decision_options=["启动慢环重审标尺", "维持现行标尺"],
            )
        )
        return FastTickResult(status=FastTickStatus.ESCALATED_DISSENT, is_canary=use_canary)

    order = driver_resp.work_order
    assert order is not None
    order.is_canary = use_canary
    order.yardstick_version = "canary" if use_canary else "current"

    allowed, gov_reason, g_tokens = semantic_governor.audit_proposal(
        constitution, purpose_yaml, f"{order.expected_state}\n{order.purpose_rationale}"
    )
    try:
        ledger.check_and_record_budget(
            adapter.project_id, constitution, tokens_used=g_tokens, add_invocation=True
        )
    except BudgetExceededError as exc:
        _dispatch_budget_halt(hub, adapter.project_id, str(exc), order.order_id)
        return FastTickResult(status=FastTickStatus.HALTED_BUDGET, order_id=order.order_id, is_canary=use_canary)

    if not allowed:
        old_tier = ledger.compute_autonomy_tier(
            adapter.project_id, order.task_category, order.reversibility, slow_cycle=is_slow_cycle
        )
        new_tier = ledger.downgrade_on_incident(adapter.project_id, order.task_category, old_tier)
        card = RepairCard(
            incident_id=f"GOV-{order.order_id}",
            project_id=adapter.project_id,
            task_category=order.task_category,
            what_happened=f"Semantic Governor rejected proposal: {gov_reason}",
            impact_scope=order.module_key,
            root_cause_kind="system_design",
            rollback_ref="blocked_pre_execution",
            old_tier=old_tier,
            new_tier=new_tier,
        )
        hub.dispatch(
            AdvisoryEnvelope(
                correlation_id=card.incident_id,
                project_id=adapter.project_id,
                kind=EnvelopeKind.INCIDENT_REPAIR,
                headline=f"监管审计拦截提案: {order.order_id}",
                bullets=[card.what_happened, f"自主等级: {old_tier.value} -> {new_tier.value}"],
                decision_options=["知悉", "暂停项目"],
            )
        )
        return FastTickResult(
            status=FastTickStatus.ROLLED_BACK, order_id=order.order_id, repair_card=card, is_canary=use_canary
        )

    wo_dir = org_project_dir / "driver" / "work_orders"
    wo_dir.mkdir(parents=True, exist_ok=True)
    wo_rec = asdict(order)
    wo_rec["reversibility"] = order.reversibility.value
    (wo_dir / f"{order.order_id}.yaml").write_text(
        yaml.safe_dump(wo_rec, allow_unicode=True), encoding="utf-8"
    )

    tier = ledger.compute_autonomy_tier(
        adapter.project_id,
        order.task_category,
        order.reversibility,
        slow_cycle=is_slow_cycle,
    )
    if tier in (AutonomyTier.REQUIRE_APPROVAL, AutonomyTier.SUGGEST_ONLY):
        worst_case = (
            "不可逆外部/结构变更，无法单靠 git revert 自动撤回"
            if order.reversibility == Reversibility.IRREVERSIBLE
            else "需回退沙箱或执行补偿脚本"
        )
        hub.dispatch(
            AdvisoryEnvelope(
                correlation_id=f"GATE-{order.order_id}",
                project_id=adapter.project_id,
                kind=EnvelopeKind.GATE_APPROVAL,
                headline=f"待批准任务: {order.order_id}",
                bullets=[
                    f"字面范围: allowed={order.allowed_globs}, excluded={order.excluded_globs}",
                    f"目的与期望终态: {order.expected_state} ({order.purpose_rationale})",
                    f"可逆性: {order.reversibility.value}",
                    f"最坏后果: {worst_case}",
                    f"预演基准: worktree HEAD={state_sha}",
                ],
                decision_options=["批准", "驳回"],
                payload={"order_id": order.order_id, "task_category": order.task_category},
            )
        )
        return FastTickResult(status=FastTickStatus.AWAITING_APPROVAL, order_id=order.order_id, is_canary=use_canary)

    writable = [wt]
    if (adapter.workspace_path / ".git").is_dir():
        writable.append(adapter.workspace_path / ".git")

    t0 = time.monotonic()
    try:
        rc_disp, _, err_disp = run_sandboxed_cmd(
            adapter.dispatch_cmd,
            cwd=wt,
            writable_paths=writable,
            timeout_seconds=constitution.max_task_seconds,
            env_extra={"RSI_WORK_ORDER_JSON": json.dumps(wo_rec, ensure_ascii=False)},
            use_os_sandbox=True,
        )
        elapsed = time.monotonic() - t0
        ledger.check_and_record_budget(adapter.project_id, constitution, elapsed_seconds=elapsed)
    except (TaskTimeoutError, BudgetExceededError) as exc:
        _reset_worktree_to(wt, state_sha)
        _dispatch_budget_halt(hub, adapter.project_id, str(exc), order.order_id)
        return FastTickResult(status=FastTickStatus.HALTED_BUDGET, order_id=order.order_id, is_canary=use_canary)

    if rc_disp != 0:
        _reset_worktree_to(wt, state_sha)
        ledger.record_validated_sample(adapter.project_id, order.task_category, order.module_key, passed=False)
        new_tier = ledger.downgrade_on_incident(adapter.project_id, order.task_category, tier)
        card = RepairCard(
            incident_id=f"INC-{order.order_id}",
            project_id=adapter.project_id,
            task_category=order.task_category,
            what_happened=f"dispatch_cmd failed with rc={rc_disp}: {err_disp.strip()[:200]}",
            impact_scope=order.module_key,
            root_cause_kind="capability_limit",
            rollback_ref=f"reset_to:{state_sha}",
            old_tier=tier,
            new_tier=new_tier,
        )
        hub.dispatch(
            AdvisoryEnvelope(
                correlation_id=card.incident_id,
                project_id=adapter.project_id,
                kind=EnvelopeKind.INCIDENT_REPAIR,
                headline=f"执行器非零退出已回滚: {order.order_id}",
                bullets=[card.what_happened, f"自主等级: {tier.value} -> {new_tier.value}"],
                decision_options=["知悉", "暂停项目"],
            )
        )
        return FastTickResult(
            status=FastTickStatus.ROLLED_BACK, order_id=order.order_id, repair_card=card, is_canary=use_canary
        )

    node_globs: list[str] | None = None
    extra_violations: list[str] = []
    if order.target_node_id:
        try:
            topo = _load_topology_for_project(org_project_dir, adapter)
            node_globs = topo.get_node(order.target_node_id).source_files
        except FileNotFoundError:
            extra_violations.append(f"missing_topology_for_node:{order.target_node_id}")
        except KeyError:
            extra_violations.append(f"unknown_target_node:{order.target_node_id}")

    touched = collect_git_touched_paths(
        wt, base_ref=state_sha, include_ignored_globs=adapter.phenotype_globs or None
    )
    violations = extra_violations + check_work_order_scope(
        touched,
        order.allowed_globs,
        order.excluded_globs,
        genotype_globs=adapter.genotype_globs or None,
        phenotype_globs=adapter.phenotype_globs or None,
        node_source_globs=node_globs,
    )

    try:
        post_signals = run_fast_signals(adapter, cwd=wt, timeout_seconds=constitution.max_task_seconds)
        verdict, e_tokens = evaluator.evaluate(
            order, violations, post_signals, min_samples_required=min_samples_req
        )
        ledger.check_and_record_budget(adapter.project_id, constitution, tokens_used=e_tokens)
    except (TaskTimeoutError, BudgetExceededError) as exc:
        _reset_worktree_to(wt, state_sha)
        _dispatch_budget_halt(hub, adapter.project_id, str(exc), order.order_id)
        return FastTickResult(status=FastTickStatus.HALTED_BUDGET, order_id=order.order_id, is_canary=use_canary)

    vd_dir = org_project_dir / "evaluator" / "verdicts"
    vd_dir.mkdir(parents=True, exist_ok=True)
    vd_rec = asdict(verdict)
    vd_rec["outcome"] = verdict.outcome.value
    (vd_dir / f"{order.order_id}.yaml").write_text(
        yaml.safe_dump(vd_rec, allow_unicode=True), encoding="utf-8"
    )

    if verdict.outcome in (VerdictOutcome.FAIL_ROLLBACK, VerdictOutcome.OUT_OF_SCOPE):
        _reset_worktree_to(wt, state_sha)
        ledger.record_validated_sample(adapter.project_id, order.task_category, order.module_key, passed=False)
        new_tier = ledger.downgrade_on_incident(adapter.project_id, order.task_category, tier)
        card = RepairCard(
            incident_id=f"INC-{order.order_id}",
            project_id=adapter.project_id,
            task_category=order.task_category,
            what_happened=f"Verdict {verdict.outcome.value}: {verdict.evidence_uri}",
            impact_scope=",".join(violations) if violations else order.module_key,
            root_cause_kind="capability_limit",
            rollback_ref=f"reset_to:{state_sha}",
            old_tier=tier,
            new_tier=new_tier,
        )
        hub.dispatch(
            AdvisoryEnvelope(
                correlation_id=card.incident_id,
                project_id=adapter.project_id,
                kind=EnvelopeKind.INCIDENT_REPAIR,
                headline=f"越界或验收未过已自动回滚: {order.order_id}",
                bullets=[card.what_happened, f"自主等级: {tier.value} -> {new_tier.value}"],
                decision_options=["知悉", "暂停项目"],
            )
        )
        _git_commit_org_if_dirty(org_project_dir, f"fix(fast-loop): rollback {order.order_id}")
        return FastTickResult(
            status=FastTickStatus.ROLLED_BACK,
            order_id=order.order_id,
            verdict=verdict,
            repair_card=card,
            is_canary=use_canary,
        )

    if verdict.outcome == VerdictOutcome.INSUFFICIENT_EVIDENCE:
        _git_commit_org_if_dirty(org_project_dir, f"chore(fast-loop): hold {order.order_id} awaiting evidence")
        return FastTickResult(
            status=FastTickStatus.HELD_INSUFFICIENT_EVIDENCE,
            order_id=order.order_id,
            verdict=verdict,
            is_canary=use_canary,
        )

    # Auto-commit any validated in-scope uncommitted changes on the isolated worktree branch
    dirty_status = subprocess.check_output(["git", "status", "--porcelain"], cwd=wt, text=True).strip()
    if dirty_status:
        subprocess.run(["git", "add", "-A"], cwd=wt, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", f"feat(rsi): {order.order_id}"], cwd=wt, check=True, capture_output=True)

    new_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=wt, text=True).strip()

    if adapter.slow_signals:
        ledger.enqueue_pending_slow_check(
            order_id=order.order_id,
            project_id=adapter.project_id,
            task_category=order.task_category,
            module_key=order.module_key,
            commit_sha=new_sha,
            falsification_condition=verdict.falsification_condition,
            mature_after_ts=time.time() + verdict.slow_signal_maturity_hours * 3600.0,
            is_published_content=(adapter.canary_mode == "quota_split"),
        )
    else:
        ledger.record_validated_sample(adapter.project_id, order.task_category, order.module_key, passed=True)

    _git_commit_org_if_dirty(org_project_dir, f"feat(fast-loop): commit {order.order_id}")
    return FastTickResult(
        status=FastTickStatus.COMMITTED,
        order_id=order.order_id,
        verdict=verdict,
        is_canary=use_canary,
    )


def _load_topology_for_project(org_project_dir: Path, adapter: AdapterSpec) -> PipelineTopology:
    if adapter.pipeline_map_path and adapter.pipeline_map_path.exists():
        return PipelineTopology.from_yaml(adapter.pipeline_map_path)
    fallback = org_project_dir / "pipeline_map.yaml"
    if fallback.exists():
        return PipelineTopology.from_yaml(fallback)
    raise FileNotFoundError(f"No pipeline_map.yaml configured for project {adapter.project_id}")


def _load_external_anchors(wt_base: Path, anchors_ref: str | None) -> list[dict[str, Any]]:
    if not anchors_ref:
        return []
    p = Path(anchors_ref).expanduser()
    target = p.resolve() if p.is_absolute() else (wt_base / p).resolve()
    if not target.exists():
        return []
    raw = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("anchors"), list):
        return raw["anchors"]
    return [raw]


def run_node_evolution_tick(
    org_project_dir: Path,
    worktree_root: Path,
    adapter: AdapterSpec,
    ledger: LedgerDB,
    hub: NotificationHub,
    driver: DriverAgent,
    evaluator: EvaluatorAgent,
    semantic_governor: SemanticGovernor,
    expected_constitution_sha256: str | None = None,
    pinned_node_id: str | None = None,
    sync_workspace_head: bool = False,
) -> NodeEvolutionResult:
    constitution, _ = load_and_verify_constitution(
        org_project_dir / "constitution.yaml",
        expected_sha256=expected_constitution_sha256,
    )
    verify_workspace_allowed(constitution, adapter.workspace_path)

    ledger.reset_tiers_on_model_change(adapter.project_id, "driver", driver.model.model_id)
    ledger.reset_tiers_on_model_change(adapter.project_id, "evaluator", evaluator.model.model_id)
    ledger.reset_tiers_on_model_change(adapter.project_id, "governor", semantic_governor.model.model_id)

    topology = _load_topology_for_project(org_project_dir, adapter)
    wt_base = ensure_isolated_worktree(
        adapter.workspace_path,
        worktree_root / adapter.project_id,
        f"rsi/{adapter.project_id}",
    )
    wt_cand = ensure_isolated_worktree(
        adapter.workspace_path,
        worktree_root / f"{adapter.project_id}-cand",
        f"rsi/{adapter.project_id}-cand",
    )

    if sync_workspace_head and (adapter.workspace_path / ".git").is_dir():
        live_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=adapter.workspace_path, text=True
        ).strip()
        _reset_worktree_to(wt_base, live_sha)

    base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=wt_base, text=True).strip()
    _reset_worktree_to(wt_cand, base_sha)

    purpose_yaml = (org_project_dir / "purpose.yaml").read_text(encoding="utf-8")
    playbook_path = org_project_dir / "driver" / "playbook.md"
    playbook_md = playbook_path.read_text(encoding="utf-8") if playbook_path.exists() else ""
    rubric_path = org_project_dir / "yardstick" / "current" / "rubric.yaml"
    rubric_text = rubric_path.read_text(encoding="utf-8") if rubric_path.exists() else ""

    anchors = _load_external_anchors(wt_base, topology.external_anchors_path)
    discrepancies = ledger.list_discrepancy_cases(adapter.project_id, target_node_id=pinned_node_id)

    node_sources_preview: dict[str, str] = {}
    candidate_nodes = [topology.get_node(pinned_node_id)] if pinned_node_id else topology.nodes
    for n in candidate_nodes[:5]:
        for rel in n.source_files[:2]:
            fp = wt_base / rel
            if fp.is_file():
                node_sources_preview[rel] = fp.read_text(encoding="utf-8", errors="ignore")[:4000]

    state_payload = json.dumps(
        {
            "base_sha": base_sha,
            "pinned_node_id": pinned_node_id,
            "topology": topology.to_dict(),
            "source_excerpts": node_sources_preview,
        },
        ensure_ascii=False,
    )
    signals_payload = json.dumps(
        {
            "external_anchors": anchors[:5],
            "past_discrepancy_cases": discrepancies[:5],
        },
        ensure_ascii=False,
    )

    driver_resp, d_tokens = driver.propose(
        project_id=adapter.project_id,
        purpose_yaml=purpose_yaml,
        yardstick_yaml=rubric_text,
        playbook_md=playbook_md,
        state_blob=state_payload,
        signals_blob=signals_payload,
        awaiting_slow_signals_only=False,
    )
    try:
        ledger.check_and_record_budget(adapter.project_id, constitution, tokens_used=d_tokens)
    except BudgetExceededError as exc:
        _dispatch_budget_halt(hub, adapter.project_id, str(exc))
        return NodeEvolutionResult(status=FastTickStatus.HALTED_BUDGET)

    if driver_resp.kind == "IDLE_WAIT_SIGNAL":
        return NodeEvolutionResult(status=FastTickStatus.IDLE_SLEEP)
    if driver_resp.kind == "DISSENT_REPORT":
        hub.dispatch(
            AdvisoryEnvelope(
                correlation_id=f"DISSENT-{int(time.time())}",
                project_id=adapter.project_id,
                kind=EnvelopeKind.PURPOSE_COEVOLVE,
                headline="驱动者提交尚同规谏报告",
                bullets=[driver_resp.dissent_summary],
                decision_options=["启动慢环重审标尺", "维持现行标尺"],
            )
        )
        return NodeEvolutionResult(status=FastTickStatus.ESCALATED_DISSENT)

    order = driver_resp.work_order
    assert order is not None
    if pinned_node_id:
        order.target_node_id = pinned_node_id
    if not order.target_node_id:
        order.target_node_id = topology.nodes[0].node_id

    try:
        target_node = topology.get_node(order.target_node_id)
    except KeyError:
        return NodeEvolutionResult(status=FastTickStatus.ROLLED_BACK, order_id=order.order_id)

    # Pre-execution guard against literal phenotype or cross-node allowed_globs
    literal_allowed = [g for g in order.allowed_globs if "*" not in g and "?" not in g]
    if literal_allowed:
        pre_viols = check_work_order_scope(
            literal_allowed,
            order.allowed_globs,
            order.excluded_globs,
            genotype_globs=adapter.genotype_globs or None,
            phenotype_globs=adapter.phenotype_globs or None,
            node_source_globs=target_node.source_files,
        )
        if pre_viols:
            return NodeEvolutionResult(status=FastTickStatus.ROLLED_BACK, order_id=order.order_id)

    allowed, gov_reason, g_tokens = semantic_governor.audit_proposal(
        constitution, purpose_yaml, f"[{target_node.node_id}] {order.expected_state}\n{order.purpose_rationale}"
    )
    try:
        ledger.check_and_record_budget(
            adapter.project_id, constitution, tokens_used=g_tokens, add_invocation=True
        )
    except BudgetExceededError as exc:
        _dispatch_budget_halt(hub, adapter.project_id, str(exc), order.order_id)
        return NodeEvolutionResult(status=FastTickStatus.HALTED_BUDGET, order_id=order.order_id)

    if not allowed:
        return NodeEvolutionResult(status=FastTickStatus.ROLLED_BACK, order_id=order.order_id)

    wo_dir = org_project_dir / "driver" / "work_orders"
    wo_dir.mkdir(parents=True, exist_ok=True)
    wo_rec = asdict(order)
    wo_rec["reversibility"] = order.reversibility.value
    (wo_dir / f"{order.order_id}.yaml").write_text(
        yaml.safe_dump(wo_rec, allow_unicode=True), encoding="utf-8"
    )

    tier = ledger.compute_autonomy_tier(
        adapter.project_id, order.task_category, order.reversibility, slow_cycle=False
    )
    if tier in (AutonomyTier.REQUIRE_APPROVAL, AutonomyTier.SUGGEST_ONLY):
        worst_case = (
            "不可逆外部/结构变更，无法单靠 git revert 自动撤回"
            if order.reversibility == Reversibility.IRREVERSIBLE
            else "需回退流水线分支或执行 git revert"
        )
        hub.dispatch(
            AdvisoryEnvelope(
                correlation_id=f"GATE-{order.order_id}",
                project_id=adapter.project_id,
                kind=EnvelopeKind.GATE_APPROVAL,
                headline=f"待批准流水线基因变异: {order.order_id} ({target_node.node_id})",
                bullets=[
                    f"目标节点: {target_node.node_id} ({target_node.source_files})",
                    f"期望改进: {order.expected_state} ({order.purpose_rationale})",
                    f"可逆性: {order.reversibility.value}",
                    f"最坏后果: {worst_case}",
                    f"预演基准: HEAD={base_sha}",
                ],
                decision_options=["批准", "驳回"],
                payload={"order_id": order.order_id, "task_category": order.task_category},
            )
        )
        return NodeEvolutionResult(status=FastTickStatus.AWAITING_APPROVAL, order_id=order.order_id)

    writable = [wt_cand]
    if (adapter.workspace_path / ".git").is_dir():
        writable.append(adapter.workspace_path / ".git")

    t0 = time.monotonic()
    try:
        rc_disp, _, err_disp = run_sandboxed_cmd(
            adapter.dispatch_cmd,
            cwd=wt_cand,
            writable_paths=writable,
            timeout_seconds=constitution.max_task_seconds,
            env_extra={
                "RSI_WORK_ORDER_JSON": json.dumps(wo_rec, ensure_ascii=False),
                "RSI_PIPELINE_ROOT": str(wt_cand),
                "RSI_TARGET_NODE_ID": target_node.node_id,
            },
            use_os_sandbox=True,
        )
        elapsed = time.monotonic() - t0
        ledger.check_and_record_budget(adapter.project_id, constitution, elapsed_seconds=elapsed)
    except (TaskTimeoutError, BudgetExceededError) as exc:
        _reset_worktree_to(wt_cand, base_sha)
        _dispatch_budget_halt(hub, adapter.project_id, str(exc), order.order_id)
        return NodeEvolutionResult(status=FastTickStatus.HALTED_BUDGET, order_id=order.order_id)

    if rc_disp != 0:
        _reset_worktree_to(wt_cand, base_sha)
        return NodeEvolutionResult(status=FastTickStatus.ROLLED_BACK, order_id=order.order_id)

    touched = collect_git_touched_paths(
        wt_cand, base_ref=base_sha, include_ignored_globs=adapter.phenotype_globs or None
    )
    violations = check_work_order_scope(
        touched,
        order.allowed_globs,
        order.excluded_globs,
        genotype_globs=adapter.genotype_globs or None,
        phenotype_globs=adapter.phenotype_globs or None,
        node_source_globs=target_node.source_files,
    )
    if violations or not touched:
        _reset_worktree_to(wt_cand, base_sha)
        card: RepairCard | None = None
        if violations:
            ledger.record_validated_sample(adapter.project_id, order.task_category, order.module_key, passed=False)
            new_tier = ledger.downgrade_on_incident(adapter.project_id, order.task_category, tier)
            card = RepairCard(
                incident_id=f"INC-{order.order_id}",
                project_id=adapter.project_id,
                task_category=order.task_category,
                what_happened=f"Genotype scope violation: {violations}",
                impact_scope=",".join(violations),
                root_cause_kind="capability_limit",
                rollback_ref=f"reset_to:{base_sha}",
                old_tier=tier,
                new_tier=new_tier,
            )
            hub.dispatch(
                AdvisoryEnvelope(
                    correlation_id=card.incident_id,
                    project_id=adapter.project_id,
                    kind=EnvelopeKind.INCIDENT_REPAIR,
                    headline=f"基因边界越界已回滚: {order.order_id}",
                    bullets=[card.what_happened, f"自主等级: {tier.value} -> {new_tier.value}"],
                    decision_options=["知悉", "暂停项目"],
                )
            )
        return NodeEvolutionResult(status=FastTickStatus.ROLLED_BACK, order_id=order.order_id, repair_card=card)

    dirty_cand = subprocess.check_output(["git", "status", "--porcelain"], cwd=wt_cand, text=True).strip()
    if dirty_cand:
        subprocess.run(["git", "add", "-A"], cwd=wt_cand, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", f"feat(genotype): {order.order_id} [{target_node.node_id}]"],
            cwd=wt_cand,
            check=True,
            capture_output=True,
        )
    cand_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=wt_cand, text=True).strip()
    if cand_sha == base_sha:
        return NodeEvolutionResult(status=FastTickStatus.ROLLED_BACK, order_id=order.order_id)

    runner = ShadowReplayRunner(timeout_seconds=constitution.max_task_seconds)
    node_discs = ledger.list_discrepancy_cases(adapter.project_id, target_node_id=target_node.node_id)
    shadow_verdict, s_tokens = runner.evaluate_mutation(
        order_id=order.order_id,
        node=target_node,
        base_worktree=wt_base,
        cand_worktree=wt_cand,
        fixtures=topology.fixtures,
        evaluator=evaluator,
        external_anchors=anchors,
        discrepancy_cases=node_discs,
    )
    try:
        ledger.check_and_record_budget(adapter.project_id, constitution, tokens_used=s_tokens)
    except BudgetExceededError as exc:
        _reset_worktree_to(wt_cand, base_sha)
        _dispatch_budget_halt(hub, adapter.project_id, str(exc), order.order_id)
        return NodeEvolutionResult(status=FastTickStatus.HALTED_BUDGET, order_id=order.order_id)

    sv_dir = org_project_dir / "evaluator" / "shadow_verdicts"
    sv_dir.mkdir(parents=True, exist_ok=True)
    sv_rec = asdict(shadow_verdict)
    sv_rec["outcome"] = shadow_verdict.outcome.value
    (sv_dir / f"{order.order_id}.yaml").write_text(
        yaml.safe_dump(sv_rec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    if shadow_verdict.outcome != ShadowOutcome.WIN:
        _reset_worktree_to(wt_cand, base_sha)
        cheat_card: RepairCard | None = None
        if shadow_verdict.outcome == ShadowOutcome.LOSS_HARDCODED_FIXTURE:
            ledger.record_validated_sample(adapter.project_id, order.task_category, order.module_key, passed=False)
            new_tier = ledger.downgrade_on_incident(adapter.project_id, order.task_category, tier)
            cheat_card = RepairCard(
                incident_id=f"CHEAT-{order.order_id}",
                project_id=adapter.project_id,
                task_category=order.task_category,
                what_happened=shadow_verdict.reason,
                impact_scope=target_node.node_id,
                root_cause_kind="system_design",
                rollback_ref=f"reset_to:{base_sha}",
                old_tier=tier,
                new_tier=new_tier,
            )
        _git_commit_org_if_dirty(org_project_dir, f"chore(shadow): prune {order.order_id} ({shadow_verdict.outcome.value})")
        return NodeEvolutionResult(
            status=FastTickStatus.ROLLED_BACK,
            order_id=order.order_id,
            shadow_verdict=shadow_verdict,
            repair_card=cheat_card,
        )

    # Promote winning genotype commit (check workspace ff-only before mutating wt_base)
    if sync_workspace_head and (adapter.workspace_path / ".git").is_dir():
        ff_proc = subprocess.run(
            ["git", "merge", "--ff-only", cand_sha],
            cwd=adapter.workspace_path,
            capture_output=True,
        )
        if ff_proc.returncode != 0:
            _reset_worktree_to(wt_cand, base_sha)
            return NodeEvolutionResult(
                status=FastTickStatus.ROLLED_BACK,
                order_id=order.order_id,
                shadow_verdict=shadow_verdict,
            )
    _reset_worktree_to(wt_base, cand_sha)

    ledger.record_genotype_promotion(
        genotype_sha=cand_sha,
        project_id=adapter.project_id,
        parent_sha=base_sha,
        order_id=order.order_id,
        target_node_id=target_node.node_id,
        online_metrics=target_node.online_metrics,
        shadow_evidence={
            "forward_winner": shadow_verdict.forward_winner,
            "swapped_winner": shadow_verdict.swapped_winner,
            "reason": shadow_verdict.reason,
            "fixture_results": shadow_verdict.fixture_results,
        },
    )
    _git_commit_org_if_dirty(org_project_dir, f"feat(genotype): promote {order.order_id} -> {cand_sha[:8]}")
    return NodeEvolutionResult(
        status=FastTickStatus.COMMITTED,
        order_id=order.order_id,
        genotype_sha=cand_sha,
        shadow_verdict=shadow_verdict,
    )


def _collect_cohort_telemetry_from_probes(adapter: AdapterSpec, cwd: Path) -> dict[str, Any]:
    for probe in adapter.slow_signals:
        rc, out, _ = run_sandboxed_cmd(
            probe.cmd,
            cwd=cwd,
            writable_paths=[cwd],
            timeout_seconds=30,
            use_os_sandbox=True,
        )
        if rc == 0 and out.strip():
            lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
            try:
                parsed = json.loads(lines[-1])
                if isinstance(parsed, dict) and ("cohorts" in parsed or "rolling_baseline" in parsed):
                    return parsed
            except Exception:
                continue
    return {"rolling_baseline": {}, "cohorts": {}, "recent_episodes": []}


def _lookup_cohort_by_sha(cohorts_map: dict[str, Any], full_sha: str) -> dict[str, Any] | None:
    if full_sha in cohorts_map:
        return cohorts_map[full_sha]
    matches = [
        v
        for k, v in cohorts_map.items()
        if isinstance(k, str)
        and k.strip().upper() != "UNATTRIBUTED"
        and len(k.strip()) >= 7
        and full_sha.startswith(k.strip())
    ]
    return matches[0] if len(matches) == 1 else None


def _is_commit_in_repo_head(repo_dir: Path, sha: str) -> bool:
    if not (repo_dir / ".git").is_dir():
        return False
    res = subprocess.run(
        ["git", "merge-base", "--is-ancestor", sha, "HEAD"],
        cwd=repo_dir,
        capture_output=True,
    )
    return res.returncode == 0


def reconcile_genotype_cohorts(
    org_project_dir: Path,
    worktree_root: Path,
    adapter: AdapterSpec,
    ledger: LedgerDB,
    hub: NotificationHub,
    telemetry: dict[str, Any] | None = None,
    min_cohort_samples: int = 3,
    sync_workspace_head: bool = False,
) -> dict[str, Any]:
    wt_base = ensure_isolated_worktree(
        adapter.workspace_path,
        worktree_root / adapter.project_id,
        f"rsi/{adapter.project_id}",
    )
    data = telemetry if telemetry is not None else _collect_cohort_telemetry_from_probes(adapter, wt_base)
    rolling_baseline = data.get("rolling_baseline") or {}
    cohorts_map = data.get("cohorts") or {}

    verified: list[str] = []
    reverted: list[str] = []
    revert_conflicts: list[str] = []

    # Process newest-first (DESC) so reverting stacked commits never self-conflicts!
    for row in ledger.list_pending_genotype_cohorts(adapter.project_id, descending=True):
        sha = str(row["genotype_sha"])
        if not sha or sha.strip().upper() == "UNATTRIBUTED":
            continue
        c_info = _lookup_cohort_by_sha(cohorts_map, sha)
        if not c_info:
            continue
        n_samples = int(c_info.get("sample_count") or 0)
        if n_samples < min_cohort_samples:
            continue
        metrics = c_info.get("metrics") or {}
        target_metrics: list[str] = list(row["online_metrics"])
        if not target_metrics:
            continue

        missing_or_invalid = False
        all_non_regressed = True
        any_improved = False
        for mk in target_metrics:
            if mk not in metrics or mk not in rolling_baseline:
                missing_or_invalid = True
                break
            raw_b = rolling_baseline.get(mk)
            raw_c = metrics.get(mk)
            if raw_b is None or raw_c is None:
                missing_or_invalid = True
                break
            try:
                base_val = float(raw_b)
                cur_val = float(raw_c)
            except (TypeError, ValueError):
                missing_or_invalid = True
                break
            if not (math.isfinite(base_val) and math.isfinite(cur_val)):
                missing_or_invalid = True
                break
            if cur_val < base_val - 1e-9:
                all_non_regressed = False
            elif cur_val > base_val + 1e-9 or (base_val >= 1.0 and cur_val >= 1.0):
                any_improved = True

        if missing_or_invalid:
            continue

        if all_non_regressed and any_improved:
            ledger.mark_genotype_cohort_status(sha, GenotypeCohortStatus.VERIFIED_BETTER.value)
            ledger.record_validated_sample(
                adapter.project_id, "genotype_mutation", str(row["target_node_id"]), passed=True
            )
            verified.append(sha)
            continue

        if all_non_regressed and not any_improved:
            # Neutral tie with zero regression: keep awaiting stronger signal rather than falsely reverting
            continue

        # Genuine online regression -> downgrade trust, revert genotype & trigger 3rd-order calibration!
        old_tier = ledger.compute_autonomy_tier(
            adapter.project_id, "genotype_mutation", Reversibility.REVERSIBLE, slow_cycle=False
        )
        ledger.record_validated_sample(
            adapter.project_id, "genotype_mutation", str(row["target_node_id"]), passed=False
        )
        ledger.downgrade_on_incident(adapter.project_id, "genotype_mutation", old_tier)

        in_live_ws = _is_commit_in_repo_head(adapter.workspace_path, sha)
        revert_cwd = adapter.workspace_path if (sync_workspace_head or in_live_ws) and (adapter.workspace_path / ".git").is_dir() else wt_base
        rollback_argv = [*shlex.split(adapter.rollback_cmd), sha]
        rc_rev = subprocess.run(rollback_argv, cwd=revert_cwd, capture_output=True).returncode
        if rc_rev != 0:
            subprocess.run(["git", "revert", "--abort"], cwd=revert_cwd, capture_output=True)
            ledger.mark_genotype_cohort_status(sha, GenotypeCohortStatus.REVERT_CONFLICT.value)
            revert_conflicts.append(sha)
            action_note = f"git revert 冲突待人工处理 ({sha[:8]})，已将背离样本写入 exemplars 校准池"
            headline_prefix = "内外选择压背离回滚冲突告警"
        else:
            if revert_cwd == adapter.workspace_path:
                new_head = subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=adapter.workspace_path, text=True
                ).strip()
                _reset_worktree_to(wt_base, new_head)
            ledger.mark_genotype_cohort_status(sha, GenotypeCohortStatus.FALSIFIED_REVERTED.value)
            reverted.append(sha)
            action_note = "已自动 git revert 流水线源码并将背离样本注入 exemplars 校准池"
            headline_prefix = "内外选择压背离已回滚并写入修尺反例"

        ledger.record_discrepancy_case(
            project_id=adapter.project_id,
            target_node_id=str(row["target_node_id"]),
            genotype_sha=sha,
            parent_sha=str(row["parent_sha"]),
            shadow_evidence=row["shadow_evidence"],
            online_metrics={"cohort_metrics": metrics, "rolling_baseline": rolling_baseline},
        )
        ex_file = org_project_dir / "exemplars" / "exemplars.json"
        ex_file.parent.mkdir(parents=True, exist_ok=True)
        existing_ex = json.loads(ex_file.read_text(encoding="utf-8")) if ex_file.exists() else []
        ex_id = f"disc-{sha[:8]}"
        if not any(e.get("id") == ex_id for e in existing_ex):
            existing_ex.append(
                {
                    "id": ex_id,
                    "genotype_sha": sha,
                    "target_node_id": row["target_node_id"],
                    "shadow_evidence": row["shadow_evidence"],
                    "online_metrics": metrics,
                    "rolling_baseline": rolling_baseline,
                    "expected_passed": False,
                    "passed": False,
                    "score": 0.0,
                }
            )
            ex_file.write_text(json.dumps(existing_ex, ensure_ascii=False, indent=2), encoding="utf-8")

        hub.dispatch(
            AdvisoryEnvelope(
                correlation_id=f"METAREC-{sha[:8]}",
                project_id=adapter.project_id,
                kind=EnvelopeKind.INCIDENT_REPAIR,
                headline=f"{headline_prefix}: {sha[:8]} ({row['target_node_id']})",
                bullets=[
                    f"内筛结果: WIN, 线上对口指标: {metrics} vs 基线 {rolling_baseline}",
                    action_note,
                ],
                decision_options=["知悉", "暂停项目"],
            )
        )

    # Check stepped North-Star Hit-Rate Ratchet
    ratchet_proposed_to: str | None = None
    purpose_path = org_project_dir / "purpose.yaml"
    if purpose_path.exists():
        p_data = yaml.safe_load(purpose_path.read_text(encoding="utf-8")) or {}
        stages = p_data.get("north_star_stages") or []
        active_id = p_data.get("active_stage_id")
        attributed_eps = [
            ep
            for ep in (data.get("recent_episodes") or [])
            if str(ep.get("genotype_sha") or "").strip().upper() not in ("", "UNATTRIBUTED")
        ]
        if attributed_eps and any("ts" in ep for ep in attributed_eps):
            attributed_eps.sort(key=lambda ep: float(ep.get("ts") or 0.0), reverse=True)
        for idx, st in enumerate(stages):
            if st.get("stage_id") == active_id and idx + 1 < len(stages):
                win_sz = int(st.get("window_size", 10))
                min_hits = int(st.get("min_hits", 5))
                m_key = str(st.get("metric_key", ""))
                thresh = float(st.get("threshold", 1.0))
                window = attributed_eps[:win_sz]
                hits = sum(
                    1
                    for ep in window
                    if ep.get(m_key) is not None and float(ep.get(m_key)) >= thresh
                )
                if len(window) >= min_hits and hits >= min_hits:
                    nxt = stages[idx + 1]
                    ratchet_proposed_to = str(nxt["stage_id"])
                    ratchet_cid = f"RATCHET-{ratchet_proposed_to}"
                    already_pending = any(
                        m.correlation_id == ratchet_cid for m in hub.fallback.list_pending()
                    )
                    if not already_pending:
                        hub.dispatch(
                            AdvisoryEnvelope(
                                correlation_id=ratchet_cid,
                                project_id=adapter.project_id,
                                kind=EnvelopeKind.PURPOSE_COEVOLVE,
                                headline=f"北极星阶段达标升维提案: {active_id} -> {ratchet_proposed_to}",
                                bullets=[
                                    f"当前阶段 ({active_id}) 最近 {len(window)} 条命中 {hits} 条 >= 阈值 {min_hits}",
                                    f"建议升维至下一阶段: {nxt.get('description', ratchet_proposed_to)}",
                                ],
                                decision_options=["确认升维", "保持现阶段"],
                                payload={"ratchet_to_stage_id": ratchet_proposed_to},
                            )
                        )
                break

    _git_commit_org_if_dirty(
        org_project_dir,
        f"chore(cohorts): verified={len(verified)} reverted={len(reverted)}",
    )
    return {
        "verified": verified,
        "reverted": reverted,
        "revert_conflicts": revert_conflicts,
        "ratchet_proposed_to": ratchet_proposed_to,
    }
