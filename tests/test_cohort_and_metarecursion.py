from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import yaml

from rsi_org.agents import CallableModelAdapter, DriverAgent, EvaluatorAgent, SemanticGovernor
from rsi_org.channels import load_hub_from_config
from rsi_org.cli import main as cli_main
from rsi_org.constitution import load_and_verify_constitution
from rsi_org.fast_loop import FastTickStatus, reconcile_genotype_cohorts, run_node_evolution_tick
from rsi_org.ledger import LedgerDB
from rsi_org.models import EnvelopeKind, GenotypeCohortStatus
from rsi_org.sandbox import load_adapter_spec


def _setup_genotype_project(tmp_path: Path) -> tuple[Path, Path, Path]:
    home = tmp_path / "rsi_home"
    repo = tmp_path / "pipeline_repo"
    repo.mkdir(parents=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)

    (repo / "tools").mkdir()
    (repo / "output").mkdir()
    (repo / "fixtures").mkdir()
    (repo / "fixtures" / "sample_input.json").write_text('{"topic": "ai_security"}', encoding="utf-8")
    (repo / "tools" / "hook_stage.py").write_text(
        "import json\n"
        "HOOK_MODE = 'v1_plain'\n"
        "if __name__ == '__main__':\n"
        "    score = 0.9 if HOOK_MODE == 'v2_conflict' else 0.6\n"
        "    print(json.dumps({'ok': True, 'proxies': {'hook_density': score}, 'phenotype': {'mode': HOOK_MODE}}))\n",
        encoding="utf-8",
    )
    # Dispatcher mutates tools/hook_stage.py inside cwd when RSI_WORK_ORDER_JSON is given
    (repo / "mutate_dispatch.py").write_text(
        "import pathlib\n"
        "p = pathlib.Path('tools/hook_stage.py')\n"
        "p.write_text(p.read_text().replace('v1_plain', 'v2_conflict'))\n",
        encoding="utf-8",
    )
    pmap = {
        "project_id": "demo-pipe",
        "fixtures": ["fixtures/sample_input.json"],
        "north_star_stages": [
            {
                "stage_id": "stage_1_1k_views",
                "description": "Hit >= 1000 views in >= 3 of last 5 videos",
                "metric_key": "hit_1k_views",
                "threshold": 1.0,
                "window_size": 5,
                "min_hits": 3,
            },
            {
                "stage_id": "stage_2_10k_views",
                "description": "Hit >= 10000 views in >= 2 of last 5 videos",
                "metric_key": "hit_10k_views",
                "threshold": 1.0,
                "window_size": 5,
                "min_hits": 2,
            },
        ],
        "nodes": [
            {
                "node_id": "N2_hook",
                "description": "Opening 3s hook generator",
                "source_files": ["tools/hook_stage.py"],
                "stage_replay_cmd": f"{sys.executable} tools/hook_stage.py",
                "fast_proxies": ["hook_density"],
                "online_metrics": ["retention_3s"],
            }
        ],
    }
    pmap_path = repo / "pipeline_map.yaml"
    pmap_path.write_text(yaml.safe_dump(pmap, sort_keys=False), encoding="utf-8")

    adapter_path = repo / "adapter.yaml"
    adapter_path.write_text(
        yaml.safe_dump(
            {
                "project_id": "demo-pipe",
                "workspace_path": str(repo),
                "genotype_globs": ["tools/**", "bin/**"],
                "phenotype_globs": ["output/**"],
                "pipeline_map_path": str(pmap_path),
                "executor": {
                    "dispatch_cmd": f"{sys.executable} mutate_dispatch.py",
                    "rollback_cmd": "git revert --no-edit",
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "chore: baseline pipeline"], cwd=repo, check=True, capture_output=True)

    assert cli_main(["init-project", "--project-id", "demo-pipe", "--purpose", "Viral quality", "--home", str(home)]) == 0
    proj_dir = home / "projects" / "demo-pipe"
    # Pre-seed sufficient validated trust samples so REVERSIBLE code evolution runs in AUTO_SILENT/TIMED_VETO
    const_data = yaml.safe_load((proj_dir / "constitution.yaml").read_text(encoding="utf-8"))
    const_data["allowed_paths"] = [str(repo)]
    (proj_dir / "constitution.yaml").write_text(yaml.safe_dump(const_data, sort_keys=False), encoding="utf-8")
    _, digest = load_and_verify_constitution(proj_dir / "constitution.yaml")
    (proj_dir / ".kernel_constitution.sha256").write_text(digest, encoding="utf-8")
    (proj_dir / "purpose.yaml").write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "purpose": "Viral quality",
                "active_stage_id": "stage_1_1k_views",
                "north_star_stages": pmap["north_star_stages"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    assert cli_main(["attach", "--project-id", "demo-pipe", "--adapter", str(adapter_path), "--home", str(home)]) == 0
    return home, proj_dir, repo


def test_node_evolution_promotes_winning_genotype_then_falsifies_reverts_and_triggers_metarecursion(
    tmp_path: Path,
) -> None:
    home, proj_dir, repo = _setup_genotype_project(tmp_path)
    base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    def _mock_model(role: str, sys_p: str, usr_p: str) -> tuple[dict, int]:
        if role == "driver":
            return {
                "kind": "WORK_ORDER",
                "work_order": {
                    "order_id": "ORD-GENO-01",
                    "task_category": "genotype_mutation",
                    "reversibility": "REVERSIBLE",
                    "target_node_id": "N2_hook",
                    "allowed_globs": ["tools/hook_stage.py"],
                    "excluded_globs": ["output/**"],
                    "expected_state": "Switch HOOK_MODE from v1_plain to v2_conflict",
                    "yardstick_items": ["hook_density"],
                    "purpose_rationale": "Increase 3s retention via concrete conflict hook",
                    "module_key": "N2_hook",
                },
            }, 30
        if role == "governor":
            return {"allowed": True, "reason": "in genotype scope"}, 10
        if role == "blind_pairwise_evaluator":
            payload = json.loads(usr_p)
            if "v2_conflict" in payload["option_b"] and "v1_plain" in payload["option_a"]:
                return {"winner": "B", "reason": "v2 sharper"}, 20
            if "v2_conflict" in payload["option_a"] and "v1_plain" in payload["option_b"]:
                return {"winner": "A", "reason": "v2 sharper"}, 20
            return {"winner": "TIE", "reason": "tie"}, 20
        return {}, 0

    model = CallableModelAdapter("test:v2", _mock_model)
    adapter = load_adapter_spec(proj_dir / "adapter.yaml")
    expected_sha = (proj_dir / ".kernel_constitution.sha256").read_text(encoding="utf-8").strip()
    hub = load_hub_from_config(home / "channels.yaml", home / "inbox")
    ledger = LedgerDB(proj_dir / "ledger.sqlite")
    try:
        evo_res = run_node_evolution_tick(
            org_project_dir=proj_dir,
            worktree_root=home / "worktrees",
            adapter=adapter,
            ledger=ledger,
            hub=hub,
            driver=DriverAgent(model),
            evaluator=EvaluatorAgent(model),
            semantic_governor=SemanticGovernor(model),
            expected_constitution_sha256=expected_sha,
            sync_workspace_head=True,
        )
        assert evo_res.status == FastTickStatus.COMMITTED
        assert evo_res.genotype_sha is not None
        cand_sha = evo_res.genotype_sha
        assert cand_sha != base_sha
        # Live workspace repo was cleanly fast-forwarded to the winning genotype commit
        assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip() == cand_sha
        assert "v2_conflict" in (repo / "tools" / "hook_stage.py").read_text(encoding="utf-8")

        pending = ledger.list_pending_genotype_cohorts("demo-pipe")
        assert len(pending) == 1
        assert pending[0]["genotype_sha"] == cand_sha

        # Now simulate Outer Selection FALSIFICATION: inner blind eval said WIN, but online retention_3s dropped!
        falsifying_telemetry = {
            "rolling_baseline": {"retention_3s": 0.62},
            "cohorts": {
                cand_sha: {
                    "sample_count": 3,
                    "metrics": {"retention_3s": 0.48},
                },
                "UNATTRIBUTED": {
                    "sample_count": 5,
                    "metrics": {"retention_3s": 0.20},
                },
            },
            "recent_episodes": [],
        }
        rec_summary = reconcile_genotype_cohorts(
            org_project_dir=proj_dir,
            worktree_root=home / "worktrees",
            adapter=adapter,
            ledger=ledger,
            hub=hub,
            telemetry=falsifying_telemetry,
            min_cohort_samples=3,
            sync_workspace_head=True,
        )
        assert rec_summary["reverted"] == [cand_sha]
        # Pipeline source code in repo was automatically git-reverted back to v1_plain!
        assert "v1_plain" in (repo / "tools" / "hook_stage.py").read_text(encoding="utf-8")
        # 3rd-order Meta-Recursion: discrepancy case recorded & negative exemplar appended
        discs = ledger.list_discrepancy_cases("demo-pipe", target_node_id="N2_hook")
        assert len(discs) == 1
        assert discs[0]["genotype_sha"] == cand_sha
        ex_file = proj_dir / "exemplars" / "exemplars.json"
        assert ex_file.exists()
        exemplars = json.loads(ex_file.read_text(encoding="utf-8"))
        assert any(ex.get("genotype_sha") == cand_sha and ex.get("expected_passed") is False for ex in exemplars)
    finally:
        ledger.close()


def test_verified_cohort_and_north_star_stage_ratchet_proposal(tmp_path: Path) -> None:
    home, proj_dir, repo = _setup_genotype_project(tmp_path)
    adapter = load_adapter_spec(proj_dir / "adapter.yaml")
    hub = load_hub_from_config(home / "channels.yaml", home / "inbox")
    ledger = LedgerDB(proj_dir / "ledger.sqlite")
    try:
        sha1 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        ledger.record_genotype_promotion(
            genotype_sha=sha1,
            project_id="demo-pipe",
            parent_sha="0000000",
            order_id="ORD-WIN-01",
            target_node_id="N2_hook",
            online_metrics=["retention_3s"],
            shadow_evidence={"forward": "cand", "swapped": "cand"},
        )
        winning_telemetry = {
            "rolling_baseline": {"retention_3s": 0.58},
            "cohorts": {
                sha1: {"sample_count": 3, "metrics": {"retention_3s": 0.67}},
            },
            "recent_episodes": [
                {"id": "E1", "genotype_sha": sha1, "hit_1k_views": 1.0},
                {"id": "E2", "genotype_sha": sha1, "hit_1k_views": 1.0},
                {"id": "E3", "genotype_sha": sha1, "hit_1k_views": 0.0},
                {"id": "E4", "genotype_sha": sha1, "hit_1k_views": 1.0},
                {"id": "E5", "genotype_sha": sha1, "hit_1k_views": 1.0},
            ],
        }
        res = reconcile_genotype_cohorts(
            org_project_dir=proj_dir,
            worktree_root=home / "worktrees",
            adapter=adapter,
            ledger=ledger,
            hub=hub,
            telemetry=winning_telemetry,
            min_cohort_samples=3,
        )
        assert res["verified"] == [sha1]
        assert res["ratchet_proposed_to"] == "stage_2_10k_views"
        pending_msgs = hub.fallback.list_pending()
        assert any(m.kind == EnvelopeKind.PURPOSE_COEVOLVE and "stage_2_10k_views" in m.headline for m in pending_msgs)
        row = ledger.get_genotype_cohort(sha1)
        assert row is not None
        assert row["status"] == GenotypeCohortStatus.VERIFIED_BETTER.value
    finally:
        ledger.close()


def test_cli_discover_and_evolve_node_subcommands(tmp_path: Path, monkeypatch) -> None:
    home, proj_dir, repo = _setup_genotype_project(tmp_path)
    out_map = tmp_path / "discovered_map.yaml"
    rc_disc = cli_main(
        [
            "discover",
            "--project-id",
            "demo-pipe",
            "--workspace",
            str(repo),
            "--output",
            str(out_map),
            "--home",
            str(home),
        ]
    )
    assert rc_disc == 0
    assert out_map.exists()

    # Test CLI evolve-node with a mock model CLI script
    mock_cli = tmp_path / "mock_model_cli.py"
    mock_cli.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "req = json.load(sys.stdin)\n"
        "role = req['role']\n"
        "if role == 'driver':\n"
        "    print(json.dumps({'kind': 'WORK_ORDER', 'work_order': {"
        "'order_id': 'ORD-CLI-01', 'task_category': 'genotype_mutation', 'reversibility': 'REVERSIBLE', "
        "'target_node_id': 'N2_hook', 'allowed_globs': ['tools/hook_stage.py'], 'excluded_globs': ['output/**'], "
        "'expected_state': 'upgrade hook', 'yardstick_items': ['hook_density'], 'purpose_rationale': 'lift 3s'}}))\n"
        "elif role == 'governor':\n"
        "    print(json.dumps({'allowed': True, 'reason': 'ok'}))\n"
        "else:\n"
        "    u = json.loads(req['user'])\n"
        "    w = 'B' if 'v2_conflict' in u['option_b'] else ('A' if 'v2_conflict' in u['option_a'] else 'TIE')\n"
        "    print(json.dumps({'winner': w, 'reason': 'sharper'}))\n",
        encoding="utf-8",
    )
    mock_cli.chmod(0o755)
    monkeypatch.setenv("RSI_ORG_MODEL_CMD", f"{sys.executable} {mock_cli}")

    rc_evo = cli_main(
        [
            "evolve-node",
            "--project-id",
            "demo-pipe",
            "--sync-workspace",
            "--home",
            str(home),
        ]
    )
    assert rc_evo == 0
    assert "v2_conflict" in (repo / "tools" / "hook_stage.py").read_text(encoding="utf-8")
