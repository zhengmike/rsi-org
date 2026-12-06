from __future__ import annotations

import subprocess
from pathlib import Path

from rsi_org.agents import (
    AnthropicModelAdapter,
    EvaluatorAgent,
    GeminiAPIModelAdapter,
    OpenAICompatibleModelAdapter,
    SubprocessCLIModelAdapter,
    VertexGcloudModelAdapter,
    _extract_json_object,
    build_auto_model_adapter,
    CallableModelAdapter,
)
from rsi_org.demo import run_quickstart_demo
from rsi_org.models import ShadowOutcome
from rsi_org.sandbox import can_use_linux_bwrap
from rsi_org.selection import ShadowReplayRunner
from rsi_org.topology import PipelineNodeSpec


def test_extract_json_object_handles_fences_and_prose() -> None:
    assert _extract_json_object('```json\n{"winner": "A", "reason": " crisp "}\n```')["winner"] == "A"
    assert _extract_json_object('Here is my verdict:\n{"allowed": true, "reason": "ok"}\nThanks!')["allowed"] is True


def test_auto_model_adapter_provider_routing() -> None:
    m_cli = build_auto_model_adapter({"RSI_ORG_MODEL_CMD": "python3 -c 'pass'"})
    assert isinstance(m_cli, SubprocessCLIModelAdapter)

    m_oai = build_auto_model_adapter({"OPENAI_API_KEY": "sk-test", "RSI_ORG_MODEL": "gpt-4.1-mini"})
    assert isinstance(m_oai, OpenAICompatibleModelAdapter)
    assert m_oai.model == "gpt-4.1-mini"

    m_ant = build_auto_model_adapter({"ANTHROPIC_API_KEY": "sk-ant-test"})
    assert isinstance(m_ant, AnthropicModelAdapter)

    m_gem = build_auto_model_adapter({"GEMINI_API_KEY": "ai-studio-key"})
    assert isinstance(m_gem, GeminiAPIModelAdapter)

    m_vtx = build_auto_model_adapter(
        {
            "GEMINI_API_KEY": "ambient-shell-key",
            "RSI_ORG_VERTEX_PROJECT": "demo-gcp-proj",
            "RSI_ORG_MODEL": "gemini-2.5-pro",
        }
    )
    assert isinstance(m_vtx, VertexGcloudModelAdapter)
    assert m_vtx.project == "demo-gcp-proj"
    assert m_vtx.model == "gemini-2.5-pro"

    m_forced = build_auto_model_adapter(
        {"OPENAI_API_KEY": "sk-1", "GEMINI_API_KEY": "gk-2", "RSI_ORG_PROVIDER": "gemini"}
    )
    assert isinstance(m_forced, GeminiAPIModelAdapter)

    m_idle = build_auto_model_adapter({})
    assert m_idle.model_id == "builtin:idle-safe"


def test_bwrap_capability_probe_is_safe_boolean() -> None:
    res = can_use_linux_bwrap()
    assert isinstance(res, bool)


def _init_git_wt(path: Path, code: str, fixtures_count: int) -> None:
    (path / "pipeline").mkdir(parents=True, exist_ok=True)
    (path / "fixtures").mkdir(parents=True, exist_ok=True)
    (path / "pipeline" / "node.py").write_text(code, encoding="utf-8")
    for idx in range(fixtures_count):
        (path / "fixtures" / f"input_{idx}.json").write_text(f'{{"idx": {idx}}}', encoding="utf-8")
    (path / "replay.py").write_text(
        'import importlib.util, json, os, pathlib\n'
        'root = pathlib.Path(os.environ["RSI_PIPELINE_ROOT"])\n'
        'spec = importlib.util.spec_from_file_location("node", root / "pipeline" / "node.py")\n'
        'mod = importlib.util.module_from_spec(spec)\n'
        'spec.loader.exec_module(mod)\n'
        'fx = json.loads(pathlib.Path(os.environ["RSI_FIXTURE_PATH"]).read_text())\n'
        'out = mod.run(fx)\n'
        'print(json.dumps({"ok": True, "proxies": {"quality": 1.0}, "phenotype": out}))\n',
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=path, check=True)
    subprocess.run(["git", "add", "."], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=path, check=True, capture_output=True)


def test_occam_anti_bloat_rejects_massive_diff_without_proxy_gain(tmp_path: Path) -> None:
    base_wt = tmp_path / "base"
    cand_wt = tmp_path / "cand"
    base_code = "def run(fx):\n    return {'msg': f'v1-{fx[\"idx\"]}'}\n"
    _init_git_wt(base_wt, base_code, fixtures_count=5)
    subprocess.run(["git", "clone", str(base_wt), str(cand_wt)], check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=cand_wt, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=cand_wt, check=True)

    bloat_lines = "\n".join(f"PADDING_{i} = {i}" for i in range(400))
    (cand_wt / "pipeline" / "node.py").write_text(
        f"def run(fx):\n    return {{'msg': f'v2-{{fx[\"idx\"]}}'}}\n{bloat_lines}\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "commit", "-am", "bloated"], cwd=cand_wt, check=True, capture_output=True)

    node = PipelineNodeSpec(
        node_id="N1",
        description="Test node",
        source_files=["pipeline/node.py"],
        stage_replay_cmd="python3 replay.py",
        fast_proxies=["quality"],
        online_metrics=["retention"],
    )
    eval_agent = EvaluatorAgent(
        CallableModelAdapter("judge", lambda r, s, u: ({"winner": "B", "reason": "ok"}, 1))
    )
    runner = ShadowReplayRunner(max_net_added_lines=350)
    verdict, tokens = runner.evaluate_mutation(
        order_id="ORD-BLOAT",
        node=node,
        base_worktree=base_wt,
        cand_worktree=cand_wt,
        fixtures=[f"fixtures/input_{i}.json" for i in range(5)],
        evaluator=eval_agent,
    )
    assert verdict.outcome == ShadowOutcome.LOSS_REGRESSION
    assert "Occam anti-bloat guard" in verdict.reason
    assert tokens == 0


def test_small_sample_warning_annotated_when_fewer_than_five_fixtures(tmp_path: Path) -> None:
    base_wt = tmp_path / "base"
    cand_wt = tmp_path / "cand"
    _init_git_wt(base_wt, "def run(fx):\n    return {'msg': 'old'}\n", fixtures_count=2)
    subprocess.run(["git", "clone", str(base_wt), str(cand_wt)], check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=cand_wt, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=cand_wt, check=True)
    (cand_wt / "pipeline" / "node.py").write_text("def run(fx):\n    return {'msg': 'sharp_new'}\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "cand"], cwd=cand_wt, check=True, capture_output=True)

    def _judge(role: str, sys_p: str, usr_p: str):
        # Always pick sharp_new regardless of position A/B
        idx_a = usr_p.find("phenotype_A")
        idx_b = usr_p.find("phenotype_B")
        pos_sharp = usr_p.find("sharp_new")
        winner = "A" if idx_a < pos_sharp < idx_b else "B"
        return ({"winner": winner, "reason": "crisper"}, 5)

    node = PipelineNodeSpec(
        node_id="N1",
        description="Test node",
        source_files=["pipeline/node.py"],
        stage_replay_cmd="python3 replay.py",
        fast_proxies=["quality"],
        online_metrics=["retention"],
    )
    runner = ShadowReplayRunner()
    verdict, _ = runner.evaluate_mutation(
        order_id="ORD-SMALL",
        node=node,
        base_worktree=base_wt,
        cand_worktree=cand_wt,
        fixtures=["fixtures/input_0.json", "fixtures/input_1.json"],
        evaluator=EvaluatorAgent(CallableModelAdapter("judge", _judge)),
    )
    assert verdict.outcome == ShadowOutcome.WIN
    assert "small_sample_warning: fixtures=2<5" in verdict.reason


def test_quickstart_demo_end_to_end(tmp_path: Path, monkeypatch) -> None:
    for key in ("RSI_ORG_MODEL_CMD", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "RSI_ORG_VERTEX_PROJECT", "VERTEX_PROJECT"):
        monkeypatch.delenv(key, raising=False)
    out_dir = tmp_path / "demo_out"
    rc = run_quickstart_demo(str(out_dir))
    assert rc == 0
    evolved_src = (out_dir / "sample_pipeline" / "pipeline" / "n1_hook.py").read_text(encoding="utf-8")
    assert "evolved G_1" in evolved_src
