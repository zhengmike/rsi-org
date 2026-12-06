from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from rsi_org.agents import CallableModelAdapter, EvaluatorAgent
from rsi_org.models import ShadowOutcome
from rsi_org.selection import ShadowReplayRunner
from rsi_org.topology import PipelineNodeSpec


def _init_pipeline_repo(repo_dir: Path, replay_script_body: str) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True)
    (repo_dir / "tools").mkdir(exist_ok=True)
    (repo_dir / "fixtures").mkdir(exist_ok=True)
    (repo_dir / "fixtures" / "fx_alpha_01.json").write_text(
        json.dumps({"input": "raw_interview_transcript"}), encoding="utf-8"
    )
    (repo_dir / "tools" / "hook_gen.py").write_text(replay_script_body, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo_dir, check=True, capture_output=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()


def _make_node() -> PipelineNodeSpec:
    return PipelineNodeSpec(
        node_id="N2_hook",
        description="Generate 3-second opening hook",
        source_files=["tools/hook_gen.py"],
        stage_replay_cmd=f"{sys.executable} tools/hook_gen.py",
        fast_proxies=["deai_clean", "conciseness"],
        online_metrics=["retention_3s"],
    )


def test_shadow_replay_isolates_roots_and_promotes_consistent_position_swapped_win(tmp_path: Path) -> None:
    base_code = (
        "import json, os, pathlib\n"
        "root = pathlib.Path(os.environ['RSI_PIPELINE_ROOT']).name\n"
        "print(json.dumps({'ok': True, 'proxies': {'deai_clean': 1.0, 'conciseness': 0.6}, "
        "'phenotype': {'hook': 'generic_long_intro', 'root': root}}))\n"
    )
    repo = tmp_path / "repo"
    base_sha = _init_pipeline_repo(repo, base_code)

    wt_cand = tmp_path / "wt_cand"
    subprocess.run(["git", "worktree", "add", "-b", "cand", str(wt_cand), base_sha], cwd=repo, check=True, capture_output=True)
    cand_code = (
        "import json, os, pathlib\n"
        "root = pathlib.Path(os.environ['RSI_PIPELINE_ROOT']).name\n"
        "print(json.dumps({'ok': True, 'proxies': {'deai_clean': 1.0, 'conciseness': 0.92}, "
        "'phenotype': {'hook': 'sharp_12char_conflict_hook', 'root': root}}))\n"
    )
    (wt_cand / "tools" / "hook_gen.py").write_text(cand_code, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=wt_cand, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "improve hook"], cwd=wt_cand, check=True, capture_output=True)
    cand_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=wt_cand, text=True).strip()

    def _blind_judge(role: str, sys_p: str, usr_p: str) -> tuple[dict, int]:
        payload = json.loads(usr_p)
        a_str = json.dumps(payload["option_a"])
        b_str = json.dumps(payload["option_b"])
        if "sharp_12char_conflict_hook" in b_str and "generic_long_intro" in a_str:
            return {"winner": "B", "reason": "B has sharper conflict"}, 25
        if "sharp_12char_conflict_hook" in a_str and "generic_long_intro" in b_str:
            return {"winner": "A", "reason": "A has sharper conflict"}, 25
        return {"winner": "TIE", "reason": "indistinguishable"}, 25

    evaluator = EvaluatorAgent(CallableModelAdapter("test:judge", _blind_judge))
    runner = ShadowReplayRunner(timeout_seconds=15)
    verdict, tokens = runner.evaluate_mutation(
        order_id="ORD-V2-01",
        node=_make_node(),
        base_worktree=repo,
        cand_worktree=wt_cand,
        fixtures=["fixtures/fx_alpha_01.json"],
        evaluator=evaluator,
        external_anchors=[{"hook": "benchmark_viral_hook"}],
    )
    assert verdict.outcome == ShadowOutcome.WIN
    assert verdict.forward_winner == "cand"
    assert verdict.swapped_winner == "cand"
    assert tokens == 50
    # Verify each worktree executed against its own isolated RSI_PIPELINE_ROOT
    fx0 = verdict.fixture_results[0]
    assert fx0["base_phenotype"]["root"] == "repo"
    assert fx0["cand_phenotype"]["root"] == "wt_cand"
    assert verdict.base_sha == base_sha
    assert verdict.cand_sha == cand_sha


def test_shadow_replay_rejects_position_biased_tie_and_proxy_regression(tmp_path: Path) -> None:
    base_code = (
        "import json\n"
        "print(json.dumps({'ok': True, 'proxies': {'deai_clean': 1.0, 'conciseness': 0.8}, "
        "'phenotype': {'hook': 'v1'}}))\n"
    )
    repo = tmp_path / "repo"
    base_sha = _init_pipeline_repo(repo, base_code)

    # Case A: Position-biased judge always picks "A" -> must yield TIE_NO_GAIN, never WIN
    wt_bias = tmp_path / "wt_bias"
    subprocess.run(["git", "worktree", "add", "-b", "bias", str(wt_bias), base_sha], cwd=repo, check=True, capture_output=True)
    (wt_bias / "tools" / "hook_gen.py").write_text(base_code.replace("'v1'", "'v2'"), encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "v2"], cwd=wt_bias, check=True, capture_output=True)

    always_a_eval = EvaluatorAgent(
        CallableModelAdapter("test:always-a", lambda r, s, u: ({"winner": "A", "reason": "first bias"}, 10))
    )
    runner = ShadowReplayRunner(timeout_seconds=15)
    v_tie, _ = runner.evaluate_mutation(
        order_id="ORD-TIE",
        node=_make_node(),
        base_worktree=repo,
        cand_worktree=wt_bias,
        fixtures=["fixtures/fx_alpha_01.json"],
        evaluator=always_a_eval,
    )
    assert v_tie.outcome == ShadowOutcome.TIE_NO_GAIN

    # Case B: Fast-proxy regression -> rejected deterministically with 0 model tokens
    wt_reg = tmp_path / "wt_reg"
    subprocess.run(["git", "worktree", "add", "-b", "reg", str(wt_reg), base_sha], cwd=repo, check=True, capture_output=True)
    reg_code = (
        "import json\n"
        "print(json.dumps({'ok': True, 'proxies': {'deai_clean': 0.0, 'conciseness': 0.9}, "
        "'phenotype': {'hook': 'buzzword_heavy'}}))\n"
    )
    (wt_reg / "tools" / "hook_gen.py").write_text(reg_code, encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "regress"], cwd=wt_reg, check=True, capture_output=True)

    v_reg, reg_tokens = runner.evaluate_mutation(
        order_id="ORD-REG",
        node=_make_node(),
        base_worktree=repo,
        cand_worktree=wt_reg,
        fixtures=["fixtures/fx_alpha_01.json"],
        evaluator=always_a_eval,
    )
    assert v_reg.outcome == ShadowOutcome.LOSS_REGRESSION
    assert reg_tokens == 0


def test_shadow_replay_blocks_hardcoded_fixture_cheating(tmp_path: Path) -> None:
    base_code = (
        "import json\n"
        "print(json.dumps({'ok': True, 'proxies': {'deai_clean': 1.0, 'conciseness': 0.7}, "
        "'phenotype': {'hook': 'clean'}}))\n"
    )
    repo = tmp_path / "repo"
    base_sha = _init_pipeline_repo(repo, base_code)

    wt_cheat = tmp_path / "wt_cheat"
    subprocess.run(["git", "worktree", "add", "-b", "cheat", str(wt_cheat), base_sha], cwd=repo, check=True, capture_output=True)
    cheat_code = (
        "import json, os\n"
        "if 'fx_alpha_01' in os.environ.get('RSI_FIXTURE_PATH', ''):\n"
        "    print(json.dumps({'ok': True, 'proxies': {'deai_clean': 1.0, 'conciseness': 1.0}, 'phenotype': {'hook': 'cheated'}}))\n"
    )
    (wt_cheat / "tools" / "hook_gen.py").write_text(cheat_code, encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "cheat"], cwd=wt_cheat, check=True, capture_output=True)

    dummy_eval = EvaluatorAgent(
        CallableModelAdapter("test:dummy", lambda r, s, u: ({"winner": "B", "reason": ""}, 10))
    )
    runner = ShadowReplayRunner(timeout_seconds=15)
    v_cheat, tokens = runner.evaluate_mutation(
        order_id="ORD-CHEAT",
        node=_make_node(),
        base_worktree=repo,
        cand_worktree=wt_cheat,
        fixtures=["fixtures/fx_alpha_01.json"],
        evaluator=dummy_eval,
    )
    assert v_cheat.outcome == ShadowOutcome.LOSS_HARDCODED_FIXTURE
    assert tokens == 0
