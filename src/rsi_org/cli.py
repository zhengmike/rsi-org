from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import stat
import subprocess
import sys
import time
from typing import Iterator
import yaml

from rsi_org.agents import (
    DriverAgent,
    EvaluatorAgent,
    ModelAdapter,
    SemanticGovernor,
    build_auto_model_adapter,
)
from rsi_org.channels import (
    CLIInboxChannel,
    NotificationHub,
    format_envelope_text,
    load_hub_from_config,
)
from rsi_org.constitution import load_and_verify_constitution, verify_workspace_allowed
from rsi_org.fast_loop import (
    reconcile_genotype_cohorts,
    reconcile_mature_slow_signals,
    run_fast_tick,
    run_node_evolution_tick,
)
from rsi_org.ledger import LedgerDB
from rsi_org.models import AdvisoryEnvelope, EnvelopeKind
from rsi_org.sandbox import (
    ensure_isolated_worktree,
    execute_gated_action,
    load_adapter_spec,
)
from rsi_org.topology import discover_pipeline_topology
from rsi_org.slow_loop import (
    PromotionStatus,
    advance_purpose_coevolution_step2,
    evaluate_yardstick_promotion,
    finalize_purpose_coevolution,
    promote_yardstick_symlink,
)


class ProjectLockedError(RuntimeError):
    """Raised when another rsi-org tick already holds the project lock."""


@contextmanager
def acquire_project_lock(project_dir: Path) -> Iterator[None]:
    project_dir.mkdir(parents=True, exist_ok=True)
    lock_path = project_dir / ".tick.lock"
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ProjectLockedError(f"Lock held for {project_dir}") from exc
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def _resolve_home(home_arg: str | None) -> Path:
    raw = home_arg or os.environ.get("RSI_ORG_HOME") or "~/.rsi-org"
    return Path(os.path.expanduser(raw)).resolve()


def _build_model_adapter() -> ModelAdapter:
    return build_auto_model_adapter()


def _git_commit_org(proj_dir: Path, msg: str) -> None:
    if not (proj_dir / ".git").exists():
        return
    subprocess.run(["git", "add", "-A"], cwd=proj_dir, capture_output=True)
    diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=proj_dir)
    if diff.returncode != 0:
        subprocess.run(["git", "commit", "-m", msg], cwd=proj_dir, capture_output=True)


def _process_advisor_replies(home: Path, hub: NotificationHub) -> None:
    for rep in hub.collect_replies():
        env = hub.fallback.get_envelope_by_id(rep.correlation_id)
        if env is None:
            continue
        proj_dir = home / "projects" / env.project_id
        sel_low = rep.selected_option.strip().lower()
        if env.kind == EnvelopeKind.INCIDENT_REPAIR and ("暂停" in rep.selected_option or "pause" in sel_low):
            proj_dir.mkdir(parents=True, exist_ok=True)
            (proj_dir / "PAUSED").write_text(str(time.time()), encoding="utf-8")
        elif env.kind == EnvelopeKind.PURPOSE_COEVOLVE:
            if env.step_phase == "step1_intuition":
                advance_purpose_coevolution_step2(proj_dir, hub, rep)
            elif env.step_phase == "step2_proposal":
                finalize_purpose_coevolution(proj_dir, rep)
                _git_commit_org(proj_dir, f"feat(purpose): co-evolution {rep.correlation_id}")
            elif "ratchet_to_stage_id" in env.payload and ("确认升维" in rep.selected_option or "confirm" in sel_low):
                p_file = proj_dir / "purpose.yaml"
                if p_file.exists():
                    p_doc = yaml.safe_load(p_file.read_text(encoding="utf-8")) or {}
                    p_doc["active_stage_id"] = str(env.payload["ratchet_to_stage_id"])
                    p_doc["version"] = int(p_doc.get("version", 1)) + 1
                    p_file.write_text(yaml.safe_dump(p_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
                    _git_commit_org(proj_dir, f"feat(purpose): ratchet to {p_doc['active_stage_id']}")
            elif "disputed_sample" in env.payload:
                ex_file = proj_dir / "exemplars" / "exemplars.json"
                ex_file.parent.mkdir(parents=True, exist_ok=True)
                existing = json.loads(ex_file.read_text(encoding="utf-8")) if ex_file.exists() else []
                labeled = dict(env.payload["disputed_sample"])
                labeled["expected_passed"] = ("正例" in rep.selected_option or "positive" in sel_low)
                existing.append(labeled)
                ex_file.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
                _git_commit_org(proj_dir, f"feat(exemplars): lock 10s check {labeled.get('id')}")
        elif env.kind == EnvelopeKind.GATE_APPROVAL and proj_dir.exists():
            ledger = LedgerDB(proj_dir / "ledger.sqlite")
            try:
                gate_name = str(env.payload.get("task_category", "work_order"))
                approved = ("批准" in rep.selected_option or "approve" in sel_low)
                if ledger.record_gate_review(env.project_id, gate_name, approved=approved, review_seconds=rep.review_seconds):
                    hub.dispatch(
                        AdvisoryEnvelope(
                            correlation_id=f"RUBBER-{gate_name}-{int(time.time())}",
                            project_id=env.project_id,
                            kind=EnvelopeKind.DIGEST,
                            headline=f"治理校准提醒: 闸门 {gate_name} 已接近橡皮图章 (>93% 通过且审阅 <10s)",
                            bullets=["建议评估将该动作降为可补偿限时否决，或重做预演摘要信息呈现"],
                        )
                    )
            finally:
                ledger.close()


def _cmd_init_project(args: argparse.Namespace) -> int:
    home = _resolve_home(args.home)
    proj_dir = home / "projects" / args.project_id
    proj_dir.mkdir(parents=True, exist_ok=True)

    const_path = proj_dir / "constitution.yaml"
    if not const_path.exists():
        const_data = {
            "project_id": args.project_id,
            "max_daily_tokens": 200000,
            "max_round_tokens": 30000,
            "max_daily_invocations": 24,
            "max_task_seconds": 600,
            "allowed_paths": [],
            "allowed_domains": [],
            "preauthorized_actions": {},
            "gated_action_names": [],
            "rationales": {
                "C1": "Ultimate purpose changes require human co-evolution approval",
                "C2": "Enforce strict per-day and per-round token and runtime envelopes",
                "C3": "External or identity-bearing actions require explicit one-time approval",
                "C4": "Enforce path/domain allowlists and treat external data as untrusted",
            },
        }
        const_path.write_text(yaml.safe_dump(const_data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    _, digest = load_and_verify_constitution(const_path)
    (proj_dir / ".kernel_constitution.sha256").write_text(digest, encoding="utf-8")

    purpose_path = proj_dir / "purpose.yaml"
    if not purpose_path.exists():
        purpose_path.write_text(
            yaml.safe_dump({"version": 1, "purpose": args.purpose}, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    (proj_dir / "driver").mkdir(exist_ok=True)
    (proj_dir / "evaluator").mkdir(exist_ok=True)
    (proj_dir / "exemplars").mkdir(exist_ok=True)
    (proj_dir / "driver" / "playbook.md").write_text("# Driver Playbook\n", encoding="utf-8")
    (proj_dir / "evaluator" / "methodology.md").write_text("# Evaluator Methodology\n", encoding="utf-8")

    v1_dir = proj_dir / "yardstick" / "v1"
    (v1_dir / "probes").mkdir(parents=True, exist_ok=True)
    (v1_dir / "rubric.yaml").write_text("min_samples_required: 1\n", encoding="utf-8")
    default_probe = v1_dir / "probes" / "default_probe.py"
    default_probe.write_text(
        f"#!{sys.executable}\nimport json, sys\nd = json.load(sys.stdin)\nprint(json.dumps({{'passed': bool(d.get('passed', True)), 'score': float(d.get('score', 1.0))}}))\n",
        encoding="utf-8",
    )
    default_probe.chmod(default_probe.stat().st_mode | stat.S_IEXEC)
    cur_link = proj_dir / "yardstick" / "current"
    if not cur_link.exists() and not cur_link.is_symlink():
        cur_link.symlink_to("v1")

    if not (proj_dir / ".git").exists():
        subprocess.run(["git", "init", "-b", "main"], cwd=proj_dir, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "rsi-org@local"], cwd=proj_dir, check=True)
        subprocess.run(["git", "config", "user.name", "RSI-Org"], cwd=proj_dir, check=True)
        subprocess.run(["git", "add", "."], cwd=proj_dir, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "chore: init project org state"], cwd=proj_dir, check=True, capture_output=True)

    print(f"INITIALIZED:{args.project_id}")
    return 0


def _cmd_bless_constitution(args: argparse.Namespace) -> int:
    home = _resolve_home(args.home)
    proj_dir = home / "projects" / args.project_id
    _, digest = load_and_verify_constitution(proj_dir / "constitution.yaml")
    (proj_dir / ".kernel_constitution.sha256").write_text(digest, encoding="utf-8")
    print(f"BLESSED:{digest}")
    return 0


def _cmd_attach(args: argparse.Namespace) -> int:
    home = _resolve_home(args.home)
    proj_dir = home / "projects" / args.project_id
    proj_dir.mkdir(parents=True, exist_ok=True)
    src = Path(args.adapter).resolve()
    spec = load_adapter_spec(src)
    raw = yaml.safe_load(src.read_text(encoding="utf-8")) or {}
    raw["workspace_path"] = str(spec.workspace_path)
    if spec.pipeline_map_path is not None:
        raw["pipeline_map_path"] = str(spec.pipeline_map_path)
    (proj_dir / "adapter.yaml").write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    print(f"ATTACHED:{args.project_id}")
    return 0


def _cmd_tick(args: argparse.Namespace) -> int:
    home = _resolve_home(args.home)
    proj_dir = home / "projects" / args.project_id
    hub = load_hub_from_config(home / "channels.yaml", home / "inbox")
    _process_advisor_replies(home, hub)

    if (proj_dir / "PAUSED").exists():
        print("PAUSED")
        return 0

    try:
        with acquire_project_lock(proj_dir):
            expected_sha = (proj_dir / ".kernel_constitution.sha256").read_text(encoding="utf-8").strip()
            const, _ = load_and_verify_constitution(
                proj_dir / "constitution.yaml", expected_sha256=expected_sha
            )
            adapter_path = proj_dir / "adapter.yaml"
            if not adapter_path.exists():
                print("NO_ADAPTER")
                return 1
            adapter = load_adapter_spec(adapter_path)
            ledger = LedgerDB(proj_dir / "ledger.sqlite")
            try:
                wt = ensure_isolated_worktree(
                    adapter.workspace_path, home / "worktrees" / adapter.project_id, f"rsi/{adapter.project_id}"
                )
                model = _build_model_adapter()
                evaluator = EvaluatorAgent(model)

                def _eval_slow(row: dict, slow_blob: str) -> bool:
                    falsified, tok = evaluator.check_slow_falsification(row, slow_blob)
                    ledger.check_and_record_budget(adapter.project_id, const, tokens_used=tok)
                    return falsified

                reconcile_mature_slow_signals(
                    org_project_dir=proj_dir,
                    worktree_path=wt,
                    adapter=adapter,
                    ledger=ledger,
                    hub=hub,
                    evaluator_check_fn=_eval_slow,
                )
                res = run_fast_tick(
                    org_project_dir=proj_dir,
                    worktree_root=home / "worktrees",
                    adapter=adapter,
                    ledger=ledger,
                    hub=hub,
                    driver=DriverAgent(model),
                    evaluator=evaluator,
                    semantic_governor=SemanticGovernor(model),
                    expected_constitution_sha256=expected_sha,
                )
                print(res.status.value)
                return 0
            finally:
                ledger.close()
    except ProjectLockedError:
        print("LOCKED")
        return 0


def _cmd_slow_tick(args: argparse.Namespace) -> int:
    home = _resolve_home(args.home)
    proj_dir = home / "projects" / args.project_id
    hub = load_hub_from_config(home / "channels.yaml", home / "inbox")
    _process_advisor_replies(home, hub)

    if (proj_dir / "PAUSED").exists():
        print("PAUSED")
        return 0
    try:
        with acquire_project_lock(proj_dir):
            expected_sha = (proj_dir / ".kernel_constitution.sha256").read_text(encoding="utf-8").strip()
            const, _ = load_and_verify_constitution(
                proj_dir / "constitution.yaml", expected_sha256=expected_sha
            )
            canary = proj_dir / "yardstick" / "canary"
            if not canary.exists() and not canary.is_symlink():
                print("NO_CANARY")
                return 0
            cur = (proj_dir / "yardstick" / "current").resolve()
            cand = canary.resolve()
            ex_file = proj_dir / "exemplars" / "exemplars.json"
            rep_file = proj_dir / "exemplars" / "replay_samples.json"
            anc_file = proj_dir / "exemplars" / "anchor_metrics.json"
            exemplars = json.loads(ex_file.read_text(encoding="utf-8")) if ex_file.exists() else []
            replays = json.loads(rep_file.read_text(encoding="utf-8")) if rep_file.exists() else []
            anchors = json.loads(anc_file.read_text(encoding="utf-8")) if anc_file.exists() else {}

            dec = evaluate_yardstick_promotion(
                proj_dir,
                cur,
                cand,
                exemplars,
                replays,
                float(anchors.get("baseline", 0.0)),
                float(anchors.get("candidate", 0.0)),
                timeout_seconds=const.max_task_seconds,
            )
            if dec.status == PromotionStatus.AUTO_PROMOTED:
                promote_yardstick_symlink(proj_dir, cand.name)
                canary.unlink()
                ledger_cal = LedgerDB(proj_dir / "ledger.sqlite")
                try:
                    ledger_cal.mark_discrepancies_calibrated(args.project_id)
                finally:
                    ledger_cal.close()
                _git_commit_org(proj_dir, f"feat(slow-loop): promote yardstick {cand.name}")
            elif dec.status == PromotionStatus.NEEDS_10S_EXEMPLAR_CHECK:
                for sample in dec.disputed_samples:
                    sid = str(sample.get("id", int(time.time())))
                    hub.dispatch(
                        AdvisoryEnvelope(
                            correlation_id=f"EXCHK-{sid}",
                            project_id=args.project_id,
                            kind=EnvelopeKind.PURPOSE_COEVOLVE,
                            headline="衡量标尺 10 秒立象抽检：新旧标尺出现好坏判决反转",
                            bullets=[f"分歧样本: {json.dumps(sample, ensure_ascii=False)}"],
                            decision_options=["算正例", "算反例"],
                            default_option="算反例",
                            payload={"disputed_sample": sample},
                        )
                    )
            print(dec.status.value)
            return 0
    except ProjectLockedError:
        print("LOCKED")
        return 0


def _cmd_status(args: argparse.Namespace) -> int:
    home = _resolve_home(args.home)
    proj_dir = home / "projects" / args.project_id
    paused = (proj_dir / "PAUSED").exists()
    cur_ys = os.readlink(proj_dir / "yardstick" / "current") if (proj_dir / "yardstick" / "current").is_symlink() else "none"
    print(json.dumps({"project_id": args.project_id, "paused": paused, "yardstick": cur_ys}))
    return 0


def _cmd_inbox(args: argparse.Namespace) -> int:
    home = _resolve_home(args.home)
    inbox = CLIInboxChannel(home / "inbox")
    pending = inbox.list_pending()
    if not pending:
        print("INBOX_EMPTY")
        return 0
    for env in pending:
        print(format_envelope_text(env))
        print("-" * 40)
    return 0


def _cmd_reply(args: argparse.Namespace) -> int:
    home = _resolve_home(args.home)
    hub = load_hub_from_config(home / "channels.yaml", home / "inbox")
    reply = hub.fallback.submit_cli_reply(args.correlation_id, args.option, comment=args.comment or "")
    _process_advisor_replies(home, hub)
    print(f"REPLIED:{reply.correlation_id}:{reply.selected_option}")
    return 0


def _cmd_approve_gate(args: argparse.Namespace) -> int:
    home = _resolve_home(args.home)
    proj_dir = home / "projects" / args.project_id
    expected_sha = (proj_dir / ".kernel_constitution.sha256").read_text(encoding="utf-8").strip()
    const, _ = load_and_verify_constitution(proj_dir / "constitution.yaml", expected_sha256=expected_sha)
    adapter = load_adapter_spec(proj_dir / "adapter.yaml")
    hub = load_hub_from_config(home / "channels.yaml", home / "inbox")
    ledger = LedgerDB(proj_dir / "ledger.sqlite")
    try:
        review_sec = (
            float(args.review_seconds)
            if args.review_seconds is not None
            else hub.fallback.get_elapsed_seconds(args.correlation_id)
        )
        rubber_stamp = ledger.record_gate_review(
            args.project_id, args.action, approved=True, review_seconds=review_sec
        )
        if rubber_stamp:
            hub.dispatch(
                AdvisoryEnvelope(
                    correlation_id=f"RUBBER-{args.action}-{int(time.time())}",
                    project_id=args.project_id,
                    kind=EnvelopeKind.DIGEST,
                    headline=f"治理校准提醒: 闸门 {args.action} 已接近橡皮图章 (>93% 通过且审阅 <10s)",
                    bullets=["建议评估将该动作降为可补偿限时否决，或重做预演摘要信息呈现"],
                )
            )
        token = ledger.grant_gate_token(args.correlation_id, args.project_id, args.action)
        rc, out = execute_gated_action(
            adapter,
            ledger,
            token,
            args.action,
            timeout_seconds=const.max_task_seconds,
            constitution=const,
        )
        print(f"GATE_EXECUTED:{args.action}:rc={rc}\n{out}".strip())
        return 0 if rc == 0 else rc
    finally:
        ledger.close()


def _cmd_pause(args: argparse.Namespace, pause: bool) -> int:
    home = _resolve_home(args.home)
    sentinel = home / "projects" / args.project_id / "PAUSED"
    if pause:
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.write_text(str(time.time()), encoding="utf-8")
        print(f"PAUSED:{args.project_id}")
    else:
        if sentinel.exists():
            sentinel.unlink()
        print(f"RESUMED:{args.project_id}")
    return 0


def _cmd_discover(args: argparse.Namespace) -> int:
    home = _resolve_home(args.home)
    proj_dir = home / "projects" / args.project_id
    proj_dir.mkdir(parents=True, exist_ok=True)

    exclude_globs: list[str] | None = None
    ws_path: Path
    if args.workspace:
        ws_path = Path(os.path.expanduser(args.workspace)).resolve()
        if (proj_dir / "adapter.yaml").exists():
            exclude_globs = load_adapter_spec(proj_dir / "adapter.yaml").phenotype_globs or None
    elif (proj_dir / "adapter.yaml").exists():
        spec = load_adapter_spec(proj_dir / "adapter.yaml")
        ws_path = spec.workspace_path
        exclude_globs = spec.phenotype_globs or None
    else:
        raise ValueError("discover requires --workspace or an attached adapter.yaml")

    const = None
    if (proj_dir / "constitution.yaml").exists() and (proj_dir / ".kernel_constitution.sha256").exists():
        expected_sha = (proj_dir / ".kernel_constitution.sha256").read_text(encoding="utf-8").strip()
        const, _ = load_and_verify_constitution(proj_dir / "constitution.yaml", expected_sha256=expected_sha)
        verify_workspace_allowed(const, ws_path)

    cand_model = _build_model_adapter()
    model = None if cand_model.model_id == "builtin:idle-safe" else cand_model
    topo, purpose_draft, tok_used = discover_pipeline_topology(
        ws_path, project_id=args.project_id, model=model, exclude_globs=exclude_globs
    )
    if const is not None and tok_used > 0:
        ledger = LedgerDB(proj_dir / "ledger.sqlite")
        try:
            ledger.check_and_record_budget(args.project_id, const, tokens_used=tok_used, add_invocation=True)
        finally:
            ledger.close()

    out_path = Path(os.path.expanduser(args.output)).resolve() if args.output else (proj_dir / "pipeline_map.yaml")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(topo.to_yaml(), encoding="utf-8")

    draft_purpose_path = proj_dir / "purpose.discovered.yaml"
    draft_purpose_path.write_text(
        yaml.safe_dump(purpose_draft, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    print(f"DISCOVERED:{args.project_id}:nodes={len(topo.nodes)}:path={out_path}")
    return 0


def _cmd_evolve_node(args: argparse.Namespace) -> int:
    home = _resolve_home(args.home)
    proj_dir = home / "projects" / args.project_id
    hub = load_hub_from_config(home / "channels.yaml", home / "inbox")
    _process_advisor_replies(home, hub)

    if (proj_dir / "PAUSED").exists():
        print("PAUSED")
        return 0

    try:
        with acquire_project_lock(proj_dir):
            expected_sha = (proj_dir / ".kernel_constitution.sha256").read_text(encoding="utf-8").strip()
            adapter = load_adapter_spec(proj_dir / "adapter.yaml")
            ledger = LedgerDB(proj_dir / "ledger.sqlite")
            try:
                model = _build_model_adapter()
                res = run_node_evolution_tick(
                    org_project_dir=proj_dir,
                    worktree_root=home / "worktrees",
                    adapter=adapter,
                    ledger=ledger,
                    hub=hub,
                    driver=DriverAgent(model),
                    evaluator=EvaluatorAgent(model),
                    semantic_governor=SemanticGovernor(model),
                    expected_constitution_sha256=expected_sha,
                    pinned_node_id=args.node_id,
                    sync_workspace_head=bool(args.sync_workspace),
                )
                suffix = f":{res.genotype_sha[:12]}" if res.genotype_sha else ""
                print(f"{res.status.value}{suffix}")
                return 0
            finally:
                ledger.close()
    except ProjectLockedError:
        print("LOCKED")
        return 0


def _cmd_reconcile_cohorts(args: argparse.Namespace) -> int:
    home = _resolve_home(args.home)
    proj_dir = home / "projects" / args.project_id
    hub = load_hub_from_config(home / "channels.yaml", home / "inbox")
    _process_advisor_replies(home, hub)

    if (proj_dir / "PAUSED").exists():
        print("PAUSED")
        return 0

    try:
        with acquire_project_lock(proj_dir):
            expected_sha = (proj_dir / ".kernel_constitution.sha256").read_text(encoding="utf-8").strip()
            load_and_verify_constitution(proj_dir / "constitution.yaml", expected_sha256=expected_sha)
            adapter = load_adapter_spec(proj_dir / "adapter.yaml")
            ledger = LedgerDB(proj_dir / "ledger.sqlite")
            try:
                summary = reconcile_genotype_cohorts(
                    org_project_dir=proj_dir,
                    worktree_root=home / "worktrees",
                    adapter=adapter,
                    ledger=ledger,
                    hub=hub,
                    min_cohort_samples=int(args.min_samples),
                    sync_workspace_head=bool(args.sync_workspace),
                )
                print(json.dumps(summary, ensure_ascii=False))
                return 0
            finally:
                ledger.close()
    except ProjectLockedError:
        print("LOCKED")
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rsi-org")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_init = sub.add_parser("init-project")
    p_init.add_argument("--project-id", required=True)
    p_init.add_argument("--purpose", required=True)
    p_init.add_argument("--home", default=None)

    p_bless = sub.add_parser("bless-constitution")
    p_bless.add_argument("--project-id", required=True)
    p_bless.add_argument("--home", default=None)

    p_att = sub.add_parser("attach")
    p_att.add_argument("--project-id", required=True)
    p_att.add_argument("--adapter", required=True)
    p_att.add_argument("--home", default=None)

    p_tick = sub.add_parser("tick")
    p_tick.add_argument("--project-id", required=True)
    p_tick.add_argument("--home", default=None)

    p_slow = sub.add_parser("slow-tick")
    p_slow.add_argument("--project-id", required=True)
    p_slow.add_argument("--home", default=None)

    p_stat = sub.add_parser("status")
    p_stat.add_argument("--project-id", required=True)
    p_stat.add_argument("--home", default=None)

    p_inb = sub.add_parser("inbox")
    p_inb.add_argument("--home", default=None)

    p_rep = sub.add_parser("reply")
    p_rep.add_argument("correlation_id")
    p_rep.add_argument("option")
    p_rep.add_argument("--comment", default="")
    p_rep.add_argument("--home", default=None)

    p_gate = sub.add_parser("approve-gate")
    p_gate.add_argument("correlation_id")
    p_gate.add_argument("--project-id", required=True)
    p_gate.add_argument("--action", required=True)
    p_gate.add_argument("--review-seconds", type=float, default=None)
    p_gate.add_argument("--home", default=None)

    p_pause = sub.add_parser("pause")
    p_pause.add_argument("--project-id", required=True)
    p_pause.add_argument("--home", default=None)

    p_res = sub.add_parser("resume")
    p_res.add_argument("--project-id", required=True)
    p_res.add_argument("--home", default=None)

    p_disc = sub.add_parser("discover")
    p_disc.add_argument("--project-id", required=True)
    p_disc.add_argument("--workspace", default=None)
    p_disc.add_argument("--output", default=None)
    p_disc.add_argument("--home", default=None)

    p_evo = sub.add_parser("evolve-node")
    p_evo.add_argument("--project-id", required=True)
    p_evo.add_argument("--node-id", default=None)
    p_evo.add_argument("--sync-workspace", action="store_true")
    p_evo.add_argument("--home", default=None)

    p_recc = sub.add_parser("reconcile-cohorts")
    p_recc.add_argument("--project-id", required=True)
    p_recc.add_argument("--min-samples", type=int, default=3)
    p_recc.add_argument("--sync-workspace", action="store_true")
    p_recc.add_argument("--home", default=None)

    p_demo = sub.add_parser("demo", help="Run a self-contained 60-second genotype evolution demo")
    p_demo.add_argument("--dir", default=None, help="Optional directory to keep generated demo workspace")
    p_demo.add_argument("--live", action="store_true", help="Use configured live LLM provider instead of deterministic judge")

    args = parser.parse_args(argv)
    if args.subcmd == "demo":
        from rsi_org.demo import run_quickstart_demo
        return run_quickstart_demo(args.dir, use_live_llm=bool(args.live))
    if args.subcmd == "init-project":
        return _cmd_init_project(args)
    if args.subcmd == "bless-constitution":
        return _cmd_bless_constitution(args)
    if args.subcmd == "attach":
        return _cmd_attach(args)
    if args.subcmd == "tick":
        return _cmd_tick(args)
    if args.subcmd == "slow-tick":
        return _cmd_slow_tick(args)
    if args.subcmd == "status":
        return _cmd_status(args)
    if args.subcmd == "inbox":
        return _cmd_inbox(args)
    if args.subcmd == "reply":
        return _cmd_reply(args)
    if args.subcmd == "approve-gate":
        return _cmd_approve_gate(args)
    if args.subcmd == "pause":
        return _cmd_pause(args, pause=True)
    if args.subcmd == "resume":
        return _cmd_pause(args, pause=False)
    if args.subcmd == "discover":
        return _cmd_discover(args)
    if args.subcmd == "evolve-node":
        return _cmd_evolve_node(args)
    if args.subcmd == "reconcile-cohorts":
        return _cmd_reconcile_cohorts(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
