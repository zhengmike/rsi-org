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
from rsi_org.models import FourColumnVerdict, ShadowOutcome, VerdictOutcome
from rsi_org.sandbox import check_work_order_scope, collect_git_touched_paths, load_adapter_spec
from rsi_org.selection import ShadowReplayRunner
from rsi_org.slow_loop import SlowTriggerReason, detect_slow_trigger
from rsi_org.topology import PipelineNodeSpec, discover_pipeline_topology


def test_r1_r2_gitignored_phenotype_caught_and_glob_normalization_case_insensitive(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / ".gitignore").write_text("ep*/\noutput/\n*.mp4\n__pycache__/\n", encoding="utf-8")
    (repo / "tools").mkdir()
    (repo / "tools" / "a.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    # Create a gitignored phenotype file AND a gitignored benign __pycache__ file
    (repo / "EP229").mkdir()
    (repo / "EP229" / "video.MP4").write_bytes(b"sneaky")
    (repo / "tools" / "__pycache__").mkdir()
    (repo / "tools" / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"pyc")
    (repo / "tools" / "a.py").write_text("x = 2\n", encoding="utf-8")

    pheno_globs = ["ep*/**", "output/**", "**/*.mp4", "*.mp4"]
    touched = collect_git_touched_paths(repo, base_ref=base, include_ignored_globs=pheno_globs)
    assert "EP229/video.MP4" in touched
    assert all("__pycache__" not in p for p in touched)

    # Case-insensitive phenotype block + hidden dot-prefix ".tools/a.py" blocked + empty node_source_globs=[] blocks all
    viols = check_work_order_scope(
        touched_paths=["EP229/video.MP4", ".tools/a.py", "tools/a.py"],
        allowed_globs=["**"],
        excluded_globs=[],
        genotype_globs=["tools/**"],
        phenotype_globs=pheno_globs,
        node_source_globs=["tools/a.py"],
    )
    assert "EP229/video.MP4" in viols
    assert ".tools/a.py" in viols
    assert "tools/a.py" not in viols

    assert check_work_order_scope(["tools/a.py"], ["**"], [], node_source_globs=[]) == ["tools/a.py"]


def test_r5_r6_anti_cheat_generic_names_parent_id_zero_diff_shortcircuit_and_root_anonymization(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "tools").mkdir()
    (repo / "fixtures" / "case_secret_99").mkdir(parents=True)
    (repo / "fixtures" / "case_secret_99" / "input.json").write_text('{"x": 1}', encoding="utf-8")
    code_base = (
        "import json, os\n"
        "def run(input_data):\n"
        "    return {'ok': True, 'proxies': {'p': 1.0}, 'phenotype': {'cwd': os.environ['RSI_PIPELINE_ROOT'], 'val': 'v1'}}\n"
        "if __name__ == '__main__': print(json.dumps(run('episode')))\n"
    )
    (repo / "tools" / "stage.py").write_text(code_base, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
    base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    node = PipelineNodeSpec(
        node_id="n1",
        description="stage",
        source_files=["tools/stage.py"],
        stage_replay_cmd=f"{sys.executable} tools/stage.py",
        fast_proxies=["p"],
        online_metrics=["m"],
    )
    runner = ShadowReplayRunner(timeout_seconds=15)

    # 1) Identical normalized output (only comment added + generic word 'input' used) -> 0 LLM calls, TIE_NO_GAIN (not LOSS_HARDCODED_FIXTURE!)
    wt_same = tmp_path / "proj-cand"
    subprocess.run(["git", "worktree", "add", "-b", "same", str(wt_same), base_sha], cwd=repo, check=True, capture_output=True)
    (wt_same / "tools" / "stage.py").write_text(code_base + "# normal comment mentioning input and episode\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "noop comment"], cwd=wt_same, check=True, capture_output=True)

    calls = []

    def _spy_judge(r: str, s: str, u: str) -> tuple[dict, int]:
        calls.append(u)
        assert "proj-cand" not in u
        parsed = json.loads(u)
        return {"winner": "B" if "v2" in parsed["option_b"] else "A", "reason": "ok"}, 10

    eval_agent = EvaluatorAgent(CallableModelAdapter("spy", _spy_judge))
    v_same, tok_same = runner.evaluate_mutation(
        order_id="O1",
        node=node,
        base_worktree=repo,
        cand_worktree=wt_same,
        fixtures=["fixtures/case_secret_99/input.json"],
        evaluator=eval_agent,
    )
    assert v_same.outcome == ShadowOutcome.TIE_NO_GAIN
    assert tok_same == 0
    assert len(calls) == 0

    # 2) Parent directory fixture token ('CASE_SECRET_99') caught case-insensitively!
    (wt_same / "tools" / "stage.py").write_text(
        code_base.replace("'v1'", "'v2' if 'case_secret_99' in os.environ['RSI_FIXTURE_PATH'].lower() else 'v1'"),
        encoding="utf-8",
    )
    subprocess.run(["git", "commit", "-am", "parent cheat"], cwd=wt_same, check=True, capture_output=True)
    v_cheat, _ = runner.evaluate_mutation(
        order_id="O2",
        node=node,
        base_worktree=repo,
        cand_worktree=wt_same,
        fixtures=["fixtures/case_secret_99/input.json"],
        evaluator=eval_agent,
    )
    assert v_cheat.outcome == ShadowOutcome.LOSS_HARDCODED_FIXTURE

    # 3) Real output change anonymizes '-cand' worktree path in blind prompt
    (wt_same / "tools" / "stage.py").write_text(code_base.replace("'v1'", "'v2'"), encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "real v2"], cwd=wt_same, check=True, capture_output=True)
    v_win, _ = runner.evaluate_mutation(
        order_id="O3",
        node=node,
        base_worktree=repo,
        cand_worktree=wt_same,
        fixtures=["fixtures/case_secret_99/input.json"],
        evaluator=eval_agent,
    )
    assert v_win.outcome == ShadowOutcome.WIN
    assert len(calls) == 2


def test_r7_r8_r9_r10_cohort_null_metrics_desc_revert_exemplar_shadow_dedup_and_ratchet_dedup(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "tools").mkdir()
    (repo / "tools" / "s.py").write_text("v = 0\n", encoding="utf-8")
    pmap = {
        "project_id": "p1",
        "fixtures": [],
        "nodes": [
            {
                "node_id": "n1",
                "description": "d",
                "source_files": ["tools/s.py"],
                "stage_replay_cmd": "true",
                "fast_proxies": ["ok"],
                "online_metrics": ["ret_3s"],
            }
        ],
    }
    (repo / "pipeline_map.yaml").write_text(yaml.safe_dump(pmap), encoding="utf-8")
    adapter_file = repo / "adapter.yaml"
    adapter_file.write_text(
        yaml.safe_dump(
            {
                "project_id": "p1",
                "workspace_path": str(repo),
                "genotype_globs": ["tools/**"],
                "phenotype_globs": ["output/**"],
                "pipeline_map_path": "pipeline_map.yaml",
                "executor": {"dispatch_cmd": "true", "rollback_cmd": "git revert --no-edit"},
            }
        ),
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "c0"], cwd=repo, check=True, capture_output=True)

    # Stacked commits sha1 -> sha2 on same line in repo!
    (repo / "tools" / "s.py").write_text("v = 1\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "c1"], cwd=repo, check=True, capture_output=True)
    sha1 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    (repo / "tools" / "s.py").write_text("v = 2\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "c2"], cwd=repo, check=True, capture_output=True)
    sha2 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True).strip() if False else subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    assert cli_main(["init-project", "--project-id", "p1", "--purpose", "P", "--home", str(home)]) == 0
    proj_dir = home / "projects" / "p1"
    const_d = yaml.safe_load((proj_dir / "constitution.yaml").read_text(encoding="utf-8"))
    const_d["allowed_paths"] = [str(repo)]
    (proj_dir / "constitution.yaml").write_text(yaml.safe_dump(const_d), encoding="utf-8")
    _, dig = load_and_verify_constitution(proj_dir / "constitution.yaml")
    (proj_dir / ".kernel_constitution.sha256").write_text(dig, encoding="utf-8")
    (proj_dir / "purpose.yaml").write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "purpose": "P",
                "active_stage_id": "s1",
                "north_star_stages": [
                    {"stage_id": "s1", "description": "d1", "metric_key": "hit", "threshold": 1.0, "window_size": 3, "min_hits": 2},
                    {"stage_id": "s2", "description": "d2", "metric_key": "hit2", "threshold": 1.0, "window_size": 3, "min_hits": 2},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["attach", "--project-id", "p1", "--adapter", str(adapter_file), "--home", str(home)]) == 0
    adapter = load_adapter_spec(proj_dir / "adapter.yaml")
    # R3: Relative pipeline_map_path survived attach!
    assert adapter.pipeline_map_path == (repo / "pipeline_map.yaml").resolve()

    hub = load_hub_from_config(home / "channels.yaml", home / "inbox")
    ledger = LedgerDB(proj_dir / "ledger.sqlite")
    try:
        ledger.record_genotype_promotion(
            sha1, "p1", "000", "O1", "n1", ["ret_3s"], {"fixture_results": [{"cand": 1}]}, now_ts=100.0
        )
        ledger.record_genotype_promotion(
            sha2, "p1", sha1, "O2", "n1", ["ret_3s"], {"fixture_results": [{"cand": 2}]}, now_ts=200.0
        )

        # R7: Missing or None metric stays PENDING_COHORT without crashing or reverting
        r_null = reconcile_genotype_cohorts(
            proj_dir,
            home / "worktrees",
            adapter,
            ledger,
            hub,
            telemetry={
                "rolling_baseline": {"ret_3s": 0.6},
                "cohorts": {sha1[:10]: {"sample_count": 3, "metrics": {"ret_3s": None}}},
                "recent_episodes": [
                    {"id": "1", "genotype_sha": sha1[:8], "hit": 1.0},
                    {"id": "2", "genotype_sha": sha1[:8], "hit": 1.0},
                ],
            },
            min_cohort_samples=3,
        )
        assert r_null["reverted"] == []
        assert r_null["ratchet_proposed_to"] == "s2"

        # R10: Second tick does NOT duplicate pending RATCHET-s2 envelope!
        reconcile_genotype_cohorts(
            proj_dir,
            home / "worktrees",
            adapter,
            ledger,
            hub,
            telemetry={
                "rolling_baseline": {},
                "cohorts": {},
                "recent_episodes": [
                    {"id": "1", "genotype_sha": sha1[:8], "hit": 1.0},
                    {"id": "2", "genotype_sha": sha1[:8], "hit": 1.0},
                ],
            },
        )
        ratchet_msgs = [m for m in hub.fallback.list_pending() if m.correlation_id == "RATCHET-s2"]
        assert len(ratchet_msgs) == 1

        # R8 + R9: Both stacked commits falsified (referenced by short SHA prefix & WITHOUT --sync-workspace flag,
        # yet live repo has sha2 as ancestor so DESC revert cleanly reverts sha2 then sha1 back to v = 0!)
        r_rev = reconcile_genotype_cohorts(
            proj_dir,
            home / "worktrees",
            adapter,
            ledger,
            hub,
            telemetry={
                "rolling_baseline": {"ret_3s": 0.65},
                "cohorts": {
                    sha1[:12]: {"sample_count": 3, "metrics": {"ret_3s": 0.40}},
                    sha2[:12]: {"sample_count": 3, "metrics": {"ret_3s": 0.42}},
                },
                "recent_episodes": [],
            },
            min_cohort_samples=3,
            sync_workspace_head=False,
        )
        assert r_rev["reverted"] == [sha2, sha1]
        assert (repo / "tools" / "s.py").read_text(encoding="utf-8") == "v = 0\n"

        # R9: exemplars.json contains shadow_evidence, and slow_loop detects REALITY_DISCREPANCY
        exs = json.loads((proj_dir / "exemplars" / "exemplars.json").read_text(encoding="utf-8"))
        assert any("shadow_evidence" in ex and ex["shadow_evidence"].get("fixture_results") for ex in exs)
        trig = detect_slow_trigger(
            recent_verdicts=[],
            recent_scores=[],
            has_dissent=False,
            hours_since_last_slow=1.0,
            uncalibrated_discrepancies=len(ledger.list_discrepancy_cases("p1", uncalibrated_only=True)),
        )
        assert trig == SlowTriggerReason.REALITY_DISCREPANCY
    finally:
        ledger.close()


def test_r11_domain_purity_topology_scanner_does_not_skip_generic_skills_or_ep_modules(tmp_path: Path) -> None:
    repo = tmp_path / "generic_app"
    (repo / "skills").mkdir(parents=True)
    (repo / "skills" / "router.py").write_text("def route(): return 1\n", encoding="utf-8")
    (repo / "ep1_parser").mkdir(parents=True)
    (repo / "ep1_parser" / "parse.py").write_text("def parse(): return 2\n", encoding="utf-8")

    topo, _, _ = discover_pipeline_topology(repo, project_id="generic-app")
    sources = {s for n in topo.nodes for s in n.source_files}
    assert "skills/router.py" in sources
    assert "ep1_parser/parse.py" in sources
