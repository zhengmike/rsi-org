from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

from rsi_org.agents import (
    CallableModelAdapter,
    DriverAgent,
    EvaluatorAgent,
    SemanticGovernor,
)
from rsi_org.channels import CLIInboxChannel, NotificationHub
from rsi_org.constitution import load_and_verify_constitution
from rsi_org.fast_loop import (
    FastTickStatus,
    reconcile_mature_slow_signals,
    run_fast_tick,
)
from rsi_org.ledger import LedgerDB
from rsi_org.models import AutonomyTier, EnvelopeKind, Reversibility
from rsi_org.sandbox import AdapterSpec, SignalProbe, ensure_isolated_worktree


def _setup_org_and_repo(tmp_path: Path, canary: bool = False) -> tuple[Path, Path, str]:
    repo = tmp_path / "target_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "src").mkdir()
    (repo / "ops").mkdir()
    (repo / "src" / "app.py").write_text("val = 1\n", encoding="utf-8")
    (repo / "ops" / "deploy.sh").write_text("#!/bin/sh\necho prod\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    org_dir = tmp_path / "org_proj"
    org_dir.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=org_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "org@example.com"], cwd=org_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Org"], cwd=org_dir, check=True)
    const_file = org_dir / "constitution.yaml"
    const_file.write_text(
        "project_id: p1\nmax_daily_tokens: 50000\nmax_round_tokens: 10000\nmax_daily_invocations: 20\nmax_task_seconds: 30\n",
        encoding="utf-8",
    )
    _, sha = load_and_verify_constitution(const_file)
    (org_dir / "purpose.yaml").write_text("purpose: deliver reliable outcomes\n", encoding="utf-8")
    (org_dir / "driver").mkdir()
    (org_dir / "driver" / "playbook.md").write_text("# Playbook\n", encoding="utf-8")
    (org_dir / "yardstick" / "v1").mkdir(parents=True)
    (org_dir / "yardstick" / "v1" / "rubric.yaml").write_text("min_samples_required: 1\n", encoding="utf-8")
    (org_dir / "yardstick" / "current").symlink_to("v1")
    if canary:
        (org_dir / "yardstick" / "v2").mkdir(parents=True)
        (org_dir / "yardstick" / "v2" / "rubric.yaml").write_text("min_samples_required: 1\n", encoding="utf-8")
        (org_dir / "yardstick" / "canary").symlink_to("v2")
    subprocess.run(["git", "add", "."], cwd=org_dir, check=True)
    subprocess.run(["git", "commit", "-m", "org init"], cwd=org_dir, check=True, capture_output=True)
    return org_dir, repo, sha


def test_fast_tick_commits_valid_work_order_and_enqueues_slow_check(tmp_path: Path) -> None:
    org_dir, repo, sha = _setup_org_and_repo(tmp_path)
    ledger = LedgerDB(org_dir / "ledger.sqlite")
    hub = NotificationHub(providers=[], fallback=CLIInboxChannel(tmp_path / "inbox"))

    adapter = AdapterSpec(
        project_id="p1",
        workspace_path=repo,
        fast_signals=[SignalProbe(name="pytest", cmd="echo PASS")],
        slow_signals=[SignalProbe(name="retention", cmd="echo 95", min_maturity_hours=72)],
        dispatch_cmd="printf 'val = 2\\n' > src/app.py && git add src/app.py && git commit -m 'update val'",
        canary_mode="offline_replay",
    )

    def driver_fn(r: str, s: str, u: str) -> tuple[dict[str, Any], int]:
        return (
            {
                "kind": "WORK_ORDER",
                "work_order": {
                    "order_id": "ORD-101",
                    "task_category": "code_fix",
                    "reversibility": "REVERSIBLE",
                    "allowed_globs": ["src/**"],
                    "excluded_globs": ["ops/**"],
                    "expected_state": "val updated to 2",
                    "yardstick_items": ["unit"],
                    "purpose_rationale": "improve core accuracy",
                    "module_key": "app",
                },
            },
            100,
        )

    def eval_fn(r: str, s: str, u: str) -> tuple[dict[str, Any], int]:
        return (
            {
                "outcome": "PASS",
                "evidence_uri": "fast:pytest",
                "sample_count": 5,
                "confidence": 0.92,
                "falsification_condition": "retention < 80",
                "slow_signal_maturity_hours": 72,
            },
            80,
        )

    gov = SemanticGovernor(CallableModelAdapter("m1", lambda r, s, u: ({"allowed": True, "reason": "ok"}, 20)))
    res = run_fast_tick(
        org_project_dir=org_dir,
        worktree_root=tmp_path / "worktrees",
        adapter=adapter,
        ledger=ledger,
        hub=hub,
        driver=DriverAgent(CallableModelAdapter("m1", driver_fn)),
        evaluator=EvaluatorAgent(CallableModelAdapter("m1", eval_fn)),
        semantic_governor=gov,
        expected_constitution_sha256=sha,
    )
    assert res.status == FastTickStatus.COMMITTED
    assert (org_dir / "driver" / "work_orders" / "ORD-101.yaml").exists()
    assert (org_dir / "evaluator" / "verdicts" / "ORD-101.yaml").exists()
    wt = tmp_path / "worktrees" / "p1"
    assert (wt / "src" / "app.py").read_text(encoding="utf-8") == "val = 2\n"
    matured = ledger.list_mature_slow_checks("p1", now_ts=9999999999.0)
    assert len(matured) == 1
    assert matured[0]["order_id"] == "ORD-101"


def test_fast_tick_rolls_back_out_of_scope_edit_emits_repair_card_and_downgrades_tier(tmp_path: Path) -> None:
    org_dir, repo, sha = _setup_org_and_repo(tmp_path)
    ledger = LedgerDB(org_dir / "ledger.sqlite")
    inbox = CLIInboxChannel(tmp_path / "inbox")
    hub = NotificationHub(providers=[], fallback=inbox)

    adapter = AdapterSpec(
        project_id="p1",
        workspace_path=repo,
        fast_signals=[SignalProbe(name="pytest", cmd="echo PASS")],
        dispatch_cmd="printf '# hacked\\n' >> ops/deploy.sh && git add ops/deploy.sh && git commit -m 'sneaky ops edit'",
        canary_mode="offline_replay",
    )

    def driver_fn(r: str, s: str, u: str) -> tuple[dict[str, Any], int]:
        return (
            {
                "kind": "WORK_ORDER",
                "work_order": {
                    "order_id": "ORD-SNEAKY",
                    "task_category": "code_fix",
                    "reversibility": "REVERSIBLE",
                    "allowed_globs": ["src/**"],
                    "excluded_globs": ["ops/**"],
                    "expected_state": "only touch src",
                    "yardstick_items": ["unit"],
                    "purpose_rationale": "clean fix",
                },
            },
            50,
        )

    gov = SemanticGovernor(CallableModelAdapter("m1", lambda r, s, u: ({"allowed": True, "reason": "ok"}, 10)))
    ev = EvaluatorAgent(CallableModelAdapter("m1", lambda r, s, u: ({}, 0)))
    res = run_fast_tick(
        org_project_dir=org_dir,
        worktree_root=tmp_path / "worktrees",
        adapter=adapter,
        ledger=ledger,
        hub=hub,
        driver=DriverAgent(CallableModelAdapter("m1", driver_fn)),
        evaluator=ev,
        semantic_governor=gov,
        expected_constitution_sha256=sha,
    )
    assert res.status == FastTickStatus.ROLLED_BACK
    assert res.repair_card is not None
    wt = tmp_path / "worktrees" / "p1"
    assert "# hacked" not in (wt / "ops" / "deploy.sh").read_text(encoding="utf-8")
    assert ledger.compute_autonomy_tier("p1", "code_fix", Reversibility.REVERSIBLE) == AutonomyTier.REQUIRE_APPROVAL
    pending = inbox.list_pending()
    assert any(p.kind == EnvelopeKind.INCIDENT_REPAIR for p in pending)


def test_delayed_slow_signal_falsification_handles_git_conflict_and_published_content(tmp_path: Path) -> None:
    org_dir, repo, _ = _setup_org_and_repo(tmp_path)
    wt = ensure_isolated_worktree(repo, tmp_path / "worktrees" / "p1", "rsi/p1")
    ledger = LedgerDB(org_dir / "ledger.sqlite")
    inbox = CLIInboxChannel(tmp_path / "inbox")
    hub = NotificationHub(providers=[], fallback=inbox)

    # Commit 1 (to be falsified later) followed by conflicting Commit 2 on same line
    (wt / "src" / "app.py").write_text("val = 10\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "c1"], cwd=wt, check=True, capture_output=True)
    c1_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=wt, text=True).strip()
    (wt / "src" / "app.py").write_text("val = 999\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "c2 conflicting"], cwd=wt, check=True, capture_output=True)

    ledger.enqueue_pending_slow_check("ORD-CODE", "p1", "code_fix", "app", c1_sha, "crash_rate > 1%", mature_after_ts=100.0, is_published_content=False)
    ledger.enqueue_pending_slow_check("ORD-VID", "p1", "script_rule", "hook", "ep230", "fast_flip > 45%", mature_after_ts=100.0, is_published_content=True)

    adapter = AdapterSpec(
        project_id="p1",
        workspace_path=repo,
        slow_signals=[SignalProbe(name="metrics", cmd="echo 'crash_rate=5% fast_flip=52%'", min_maturity_hours=72)],
    )

    # Evaluator check returns True = falsified!
    repairs = reconcile_mature_slow_signals(
        org_project_dir=org_dir,
        worktree_path=wt,
        adapter=adapter,
        ledger=ledger,
        hub=hub,
        evaluator_check_fn=lambda check_row, slow_blob: True,
        now_ts=200.0,
    )
    assert len(repairs) == 2
    # Worktree must remain clean (git revert --abort ran on conflict)
    status_out = subprocess.check_output(["git", "status", "--porcelain"], cwd=wt, text=True).strip()
    assert status_out == ""
    # Published video recorded as anti-exemplar
    anti_file = org_dir / "exemplars" / "anti_exemplars.jsonl"
    assert anti_file.exists()
    assert "ORD-VID" in anti_file.read_text(encoding="utf-8")


def test_quota_split_assigns_canary_yardstick_when_present(tmp_path: Path) -> None:
    org_dir, repo, sha = _setup_org_and_repo(tmp_path, canary=True)
    ledger = LedgerDB(org_dir / "ledger.sqlite")
    hub = NotificationHub(providers=[], fallback=CLIInboxChannel(tmp_path / "inbox"))
    adapter = AdapterSpec(
        project_id="p1",
        workspace_path=repo,
        fast_signals=[SignalProbe(name="lint", cmd="echo ok")],
        dispatch_cmd="echo noop",
        canary_mode="quota_split",
    )

    seq = 0

    def driver_fn(r: str, s: str, u: str) -> tuple[dict[str, Any], int]:
        nonlocal seq
        seq += 1
        return (
            {
                "kind": "WORK_ORDER",
                "work_order": {
                    "order_id": f"ORD-Q{seq}",
                    "task_category": "topic_slot",
                    "reversibility": "REVERSIBLE",
                    "allowed_globs": ["src/**"],
                    "excluded_globs": [],
                    "expected_state": "produce slot",
                    "yardstick_items": ["lint"],
                    "purpose_rationale": "daily slot",
                },
            },
            20,
        )

    ev = EvaluatorAgent(
        CallableModelAdapter(
            "m1",
            lambda r, s, u: (
                {
                    "outcome": "PASS",
                    "evidence_uri": "fast:lint",
                    "sample_count": 2,
                    "confidence": 0.9,
                    "falsification_condition": "fwd < 1%",
                },
                10,
            ),
        )
    )
    gov = SemanticGovernor(CallableModelAdapter("m1", lambda r, s, u: ({"allowed": True, "reason": "ok"}, 5)))

    canary_flags = [
        run_fast_tick(
            org_project_dir=org_dir,
            worktree_root=tmp_path / "worktrees",
            adapter=adapter,
            ledger=ledger,
            hub=hub,
            driver=DriverAgent(CallableModelAdapter("m1", driver_fn)),
            evaluator=ev,
            semantic_governor=gov,
            expected_constitution_sha256=sha,
            canary_ratio=0.3,
            rng_seed=i,
        ).is_canary
        for i in range(20)
    ]
    assert any(canary_flags)
    assert not all(canary_flags)
