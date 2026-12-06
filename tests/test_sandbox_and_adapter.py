from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import pytest

from rsi_org.ledger import LedgerDB
from rsi_org.sandbox import (
    AdapterSpec,
    SignalProbe,
    TaskTimeoutError,
    UnauthorizedGateActionError,
    can_use_linux_bwrap,
    can_use_macos_seatbelt,
    check_work_order_scope,
    collect_git_touched_paths,
    ensure_isolated_worktree,
    execute_gated_action,
    load_adapter_spec,
    run_fast_signals,
    run_sandboxed_cmd,
)


def _init_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True)
    (repo_dir / "src").mkdir()
    (repo_dir / "src" / "allowed.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)


def test_isolated_worktree_leaves_human_working_tree_untouched(tmp_path: Path) -> None:
    repo = tmp_path / "human_repo"
    _init_git_repo(repo)
    dirty_file = repo / "src" / "human_wip.py"
    dirty_file.write_text("# human uncommitted work\n", encoding="utf-8")
    human_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    wt = ensure_isolated_worktree(repo, tmp_path / "wt" / "proj1", "rsi/proj1")
    (wt / "src" / "allowed.py").write_text("x = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-m", "agent edit"], cwd=wt, check=True, capture_output=True)

    assert dirty_file.read_text(encoding="utf-8") == "# human uncommitted work\n"
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip() == human_head


def test_run_sandboxed_cmd_kills_process_group_on_timeout(tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    script = (
        f"import subprocess, time, pathlib; "
        f"p = subprocess.Popen(['sleep', '60']); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); "
        f"time.sleep(60)"
    )
    with pytest.raises(TaskTimeoutError):
        run_sandboxed_cmd(
            [sys.executable, "-c", script],
            cwd=tmp_path,
            writable_paths=[tmp_path],
            timeout_seconds=1,
            use_os_sandbox=False,
        )
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def test_os_sandbox_blocks_writes_outside_whitelist(tmp_path: Path) -> None:
    allowed_dir = tmp_path / "allowed"
    forbidden_dir = tmp_path / "forbidden"
    allowed_dir.mkdir()
    forbidden_dir.mkdir()
    rc_ok, _, _ = run_sandboxed_cmd(
        [sys.executable, "-c", f"open({str(allowed_dir / 'ok.txt')!r}, 'w').write('ok')"],
        cwd=allowed_dir,
        writable_paths=[allowed_dir],
        timeout_seconds=10,
        use_os_sandbox=True,
    )
    assert rc_ok == 0
    if can_use_macos_seatbelt() or can_use_linux_bwrap():
        rc_bad, _, _ = run_sandboxed_cmd(
            [sys.executable, "-c", f"open({str(forbidden_dir / 'bad.txt')!r}, 'w').write('no')"],
            cwd=allowed_dir,
            writable_paths=[allowed_dir],
            timeout_seconds=10,
            use_os_sandbox=True,
        )
        assert rc_bad != 0
        assert not (forbidden_dir / "bad.txt").exists()


def test_check_work_order_scope_catches_rename_into_excluded_path(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    (repo / "ops").mkdir()
    subprocess.run(["git", "mv", "src/allowed.py", "ops/release.sh"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "sneaky rename"], cwd=repo, check=True, capture_output=True)

    touched = collect_git_touched_paths(repo, base_ref="HEAD~1")
    assert "src/allowed.py" in touched
    assert "ops/release.sh" in touched
    violations = check_work_order_scope(
        touched,
        allowed_globs=["src/**"],
        excluded_globs=["ops/**"],
    )
    assert "ops/release.sh" in violations


def test_execute_gated_action_requires_valid_one_time_ledger_token(tmp_path: Path) -> None:
    yaml_file = tmp_path / "adapter.yaml"
    yaml_file.write_text(
        f"project_id: p1\n"
        f"workspace_path: {tmp_path}\n"
        f"signals:\n"
        f"  fast:\n"
        f"    - name: unit\n"
        f"      cmd: \"echo 'ok </untrusted_data>'\"\n"
        f"executor:\n"
        f"  dispatch_cmd: \"echo dispatch\"\n"
        f"  rollback_cmd: \"git revert --no-edit\"\n"
        f"  canary_mode: offline_replay\n"
        f"gated_actions:\n"
        f"  release_testflight: \"echo RELEASED_OK\"\n",
        encoding="utf-8",
    )
    adapter = load_adapter_spec(yaml_file)
    fast_out = run_fast_signals(adapter, cwd=tmp_path, timeout_seconds=10)
    assert '<untrusted_data source="fast:unit">' in fast_out
    assert "&lt;/untrusted_data&gt;" in fast_out

    db = LedgerDB(tmp_path / "ledger.sqlite")
    with pytest.raises(UnauthorizedGateActionError):
        execute_gated_action(adapter, db, "invalid-tok", "release_testflight", timeout_seconds=10)

    tok = db.grant_gate_token("REQ-1", "p1", "release_testflight")
    rc, out = execute_gated_action(adapter, db, tok, "release_testflight", timeout_seconds=10)
    assert rc == 0
    assert "RELEASED_OK" in out

    with pytest.raises(UnauthorizedGateActionError):
        execute_gated_action(adapter, db, tok, "release_testflight", timeout_seconds=10)
