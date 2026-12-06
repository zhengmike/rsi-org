from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys

from rsi_org.cli import ProjectLockedError, acquire_project_lock, main


def _init_dummy_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "src").mkdir()
    (repo / "src" / "main.py").write_text("v = 0\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


def test_cli_tick_exits_cleanly_when_project_lock_held(tmp_path: Path) -> None:
    home = tmp_path / "rsi_home"
    assert main(["init-project", "--project-id", "demo", "--purpose", "test lock", "--home", str(home)]) == 0
    proj_dir = home / "projects" / "demo"

    with acquire_project_lock(proj_dir):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                f"from rsi_org.cli import main; raise SystemExit(main(['tick', '--project-id', 'demo', '--home', {str(home)!r}]))",
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0
        assert "LOCKED" in proc.stdout


def test_cli_pause_blocks_tick_and_resume_restores(tmp_path: Path, capsys) -> None:
    home = tmp_path / "rsi_home"
    assert main(["init-project", "--project-id", "demo", "--purpose", "test pause", "--home", str(home)]) == 0
    assert main(["pause", "--project-id", "demo", "--home", str(home)]) == 0
    assert main(["tick", "--project-id", "demo", "--home", str(home)]) == 0
    out = capsys.readouterr().out
    assert "PAUSED" in out
    assert main(["resume", "--project-id", "demo", "--home", str(home)]) == 0
    assert not (home / "projects" / "demo" / "PAUSED").exists()


def test_end_to_end_init_attach_fast_tick_inbox_and_gated_action(tmp_path: Path, monkeypatch, capsys) -> None:
    home = tmp_path / "rsi_home"
    repo = tmp_path / "app_repo"
    _init_dummy_repo(repo)
    released_marker = repo / "released.flag"

    # Mock LLM CLI script
    llm_script = tmp_path / "fake_llm.py"
    llm_script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "req = json.load(sys.stdin)\n"
        "role = req['role']\n"
        "if role == 'driver':\n"
        "    out = {\n"
        "        'kind': 'WORK_ORDER',\n"
        "        'work_order': {\n"
        "            'order_id': 'ORD-E2E-1',\n"
        "            'task_category': 'code_fix',\n"
        "            'reversibility': 'REVERSIBLE',\n"
        "            'allowed_globs': ['src/**'],\n"
        "            'excluded_globs': [],\n"
        "            'expected_state': 'v = 1',\n"
        "            'yardstick_items': ['unit'],\n"
        "            'purpose_rationale': 'advance goal',\n"
        "        },\n"
        "        '_tokens_used': 40,\n"
        "    }\n"
        "elif role == 'governor':\n"
        "    out = {'allowed': True, 'reason': 'ok', '_tokens_used': 10}\n"
        "else:\n"
        "    out = {\n"
        "        'outcome': 'PASS',\n"
        "        'evidence_uri': 'fast:unit',\n"
        "        'sample_count': 2,\n"
        "        'confidence': 0.95,\n"
        "        'falsification_condition': 'none',\n"
        "        '_tokens_used': 20,\n"
        "    }\n"
        "print(json.dumps(out))\n",
        encoding="utf-8",
    )
    llm_script.chmod(llm_script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("RSI_ORG_MODEL_CMD", str(llm_script))

    adapter_yaml = tmp_path / "adapter.yaml"
    adapter_yaml.write_text(
        f"project_id: app\n"
        f"workspace_path: {repo}\n"
        f"signals:\n"
        f"  fast:\n"
        f"    - name: unit\n"
        f"      cmd: \"echo ok\"\n"
        f"executor:\n"
        f"  dispatch_cmd: \"printf 'v = 1\\\\n' > src/main.py && git add src/main.py && git commit -m 'e2e'\"\n"
        f"  rollback_cmd: \"git revert --no-edit\"\n"
        f"  canary_mode: offline_replay\n"
        f"gated_actions:\n"
        f"  ship_release: \"touch {released_marker}\"\n",
        encoding="utf-8",
    )

    assert main(["init-project", "--project-id", "app", "--purpose", "ship reliable app", "--home", str(home)]) == 0
    assert (home / "projects" / "app" / ".kernel_constitution.sha256").exists()
    assert main(["attach", "--project-id", "app", "--adapter", str(adapter_yaml), "--home", str(home)]) == 0
    assert main(["tick", "--project-id", "app", "--home", str(home)]) == 0
    wt = home / "worktrees" / "app"
    assert (wt / "src" / "main.py").read_text(encoding="utf-8") == "v = 1\n"
    assert not released_marker.exists()

    # Trigger 15 fast gate approvals (<10s) to verify both gated action execution and rubber-stamp calibration digest
    capsys.readouterr()
    for idx in range(15):
        assert (
            main(
                [
                    "approve-gate",
                    f"REQ-SHIP-{idx}",
                    "--project-id",
                    "app",
                    "--action",
                    "ship_release",
                    "--review-seconds",
                    "2.0",
                    "--home",
                    str(home),
                ]
            )
            == 0
        )
    assert released_marker.exists()
    assert main(["inbox", "--home", str(home)]) == 0
    inbox_out = capsys.readouterr().out
    assert "橡皮图章" in inbox_out
