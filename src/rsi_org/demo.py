from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import yaml

from rsi_org.agents import (
    CallableModelAdapter,
    DriverAgent,
    EvaluatorAgent,
    ModelAdapter,
    SemanticGovernor,
    build_auto_model_adapter,
)
from rsi_org.channels import load_hub_from_config
from rsi_org.fast_loop import run_node_evolution_tick
from rsi_org.ledger import LedgerDB
from rsi_org.sandbox import load_adapter_spec


def _scaffold_quickstart_repo(repo_dir: Path) -> None:
    (repo_dir / "pipeline").mkdir(parents=True, exist_ok=True)
    (repo_dir / "ops" / "fixtures").mkdir(parents=True, exist_ok=True)
    (repo_dir / "outputs").mkdir(parents=True, exist_ok=True)

    (repo_dir / "pipeline" / "__init__.py").write_text("", encoding="utf-8")
    # Baseline G_0: verbose corporate-slop intro that buries the engineering metric
    (repo_dir / "pipeline" / "n1_hook.py").write_text(
        '''"""Node N1: Synthesize opening technical hook from release telemetry."""
from __future__ import annotations


def synthesize_hook(case: dict) -> str:
    topic = case["system"]
    delta = case["metric_delta"]
    pain = case["failure_mode"]
    return (
        f"In today's fast-paced AI landscape, we are thrilled to delve into {topic}. "
        f"Teams facing {pain} eventually saw {delta}."
    )
''',
        encoding="utf-8",
    )
    (repo_dir / "pipeline" / "n2_verifier.py").write_text(
        '''"""Node N2: Verify factual metric preservation."""
from __future__ import annotations


def verify_claim(hook: str, case: dict) -> bool:
    return case["metric_delta"] in hook
''',
        encoding="utf-8",
    )

    fixtures = [
        {"id": "fx_01", "system": "PgBouncer Pooler", "metric_delta": "p99 dropped 68%", "failure_mode": "connection storms"},
        {"id": "fx_02", "system": "Rust Tokenizer", "metric_delta": "CPU cut by 4.2x", "failure_mode": "GC pauses"},
        {"id": "fx_03", "system": "KV-Cache Quantizer", "metric_delta": "VRAM halved to 14GB", "failure_mode": "OOM crashes"},
        {"id": "fx_04", "system": "SQLite WAL Index", "metric_delta": "write throughput +310%", "failure_mode": "lock contention"},
        {"id": "fx_05", "system": "eBPF Packet Filter", "metric_delta": "tail latency <0.4ms", "failure_mode": "SYN floods"},
    ]
    for fx in fixtures:
        (repo_dir / "ops" / "fixtures" / f"{fx['id']}.json").write_text(
            json.dumps(fx, indent=2), encoding="utf-8"
        )

    # Read-only stage replay runner
    (repo_dir / "ops" / "replay_node.py").write_text(
        '''#!/usr/bin/env python3
from __future__ import annotations
import ast, importlib.util, json, os, pathlib, re

root = pathlib.Path(os.environ["RSI_PIPELINE_ROOT"])
fx = json.loads(pathlib.Path(os.environ["RSI_FIXTURE_PATH"]).read_text(encoding="utf-8"))
src_path = root / "pipeline" / "n1_hook.py"
ast.parse(src_path.read_text(encoding="utf-8"))

spec = importlib.util.spec_from_file_location("n1_hook", src_path)
mod = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(mod)

hook = mod.synthesize_hook(fx)
slop_hits = len(re.findall(r"fast-paced|thrilled|delve|landscape", hook, re.I))
first_clause = hook.split(".")[0]
metric_upfront = 1.0 if fx["metric_delta"] in first_clause else 0.0
proxies = {
    "syntax_ok": 1.0,
    "zero_slop": 1.0 if slop_hits == 0 else 0.0,
    "metric_upfront": metric_upfront,
}
print(json.dumps({"ok": True, "proxies": proxies, "phenotype": {"hook": hook, "words": len(hook.split())}}))
''',
        encoding="utf-8",
    )

    # Candidate genotype mutator (rewrites pipeline source code, NEVER output episodes)
    (repo_dir / "ops" / "mutate_node.py").write_text(
        '''#!/usr/bin/env python3
from __future__ import annotations
import pathlib, sys

target = pathlib.Path("pipeline/n1_hook.py")
target.write_text(
    """\\"\\"\\"Node N1: Synthesize conflict-first engineering hook (evolved G_1).\\"\\"\\"
from __future__ import annotations


def synthesize_hook(case: dict) -> str:
    return f"{case['metric_delta']} under {case['failure_mode']}: how {case['system']} fixed it."
""",
    encoding="utf-8",
)
print("MUTATED:pipeline/n1_hook.py")
sys.exit(0)
''',
        encoding="utf-8",
    )

    pipeline_map = {
        "project_id": "quickstart-demo",
        "fixtures": [f"ops/fixtures/fx_0{i}.json" for i in range(1, 6)],
        "external_anchors": [
            {"pattern": "Metric-first opening (<15 words) with zero AI filler words", "example": "p99 dropped 68% under connection storms: how PgBouncer fixed it."}
        ],
        "north_star_stages": [
            {"stage_id": "stage_1_high_retention", "description": ">=50% reader retention", "metric_key": "retention", "threshold": 0.5, "window_size": 10, "min_hits": 5}
        ],
        "nodes": [
            {
                "node_id": "N1_hook_synthesis",
                "description": "Opening technical hook generator",
                "source_files": ["pipeline/n1_hook.py"],
                "stage_replay_cmd": f"{sys.executable} ops/replay_node.py",
                "fast_proxies": ["syntax_ok", "zero_slop", "metric_upfront"],
                "online_metrics": ["retention_3s", "organic_share_rate"],
                "upstream_nodes": [],
            },
            {
                "node_id": "N2_claim_verifier",
                "description": "Metric preservation verifier",
                "source_files": ["pipeline/n2_verifier.py"],
                "stage_replay_cmd": f"{sys.executable} ops/replay_node.py",
                "fast_proxies": ["syntax_ok"],
                "online_metrics": ["trust_score"],
                "upstream_nodes": ["N1_hook_synthesis"],
            },
        ],
    }
    (repo_dir / "ops" / "pipeline_map.yaml").write_text(
        yaml.safe_dump(pipeline_map, sort_keys=False), encoding="utf-8"
    )

    adapter_cfg = {
        "project_id": "quickstart-demo",
        "workspace_path": str(repo_dir),
        "genotype_globs": ["pipeline/**", "ops/**"],
        "phenotype_globs": ["outputs/**", "*.md"],
        "pipeline_map_path": "ops/pipeline_map.yaml",
        "signals": {"fast": [], "slow": []},
        "executor": {
            "dispatch_cmd": f"{sys.executable} ops/mutate_node.py",
            "rollback_cmd": "git revert --no-edit",
            "canary_mode": "offline_replay",
        },
    }
    (repo_dir / "ops" / "adapter.yaml").write_text(
        yaml.safe_dump(adapter_cfg, sort_keys=False), encoding="utf-8"
    )

    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "demo@rsi-org.local"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "RSI-Org Demo"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "chore: baseline G_0 pipeline"], cwd=repo_dir, check=True, capture_output=True)


def _offline_demo_model() -> ModelAdapter:
    def _fn(role: str, sys_prompt: str, usr_payload: str) -> tuple[dict[str, Any], int]:
        if role == "driver":
            return (
                {
                    "kind": "WORK_ORDER",
                    "work_order": {
                        "order_id": "ORD-DEMO-001",
                        "task_category": "genotype_evolve",
                        "reversibility": "REVERSIBLE",
                        "allowed_globs": ["pipeline/n1_hook.py"],
                        "excluded_globs": ["outputs/**"],
                        "expected_state": "Eliminate AI filler words and front-load metric_delta in clause 1",
                        "yardstick_items": ["zero_slop", "metric_upfront"],
                        "purpose_rationale": "Engineers bounce within 3s when metrics are buried behind corporate filler",
                        "target_node_id": "N1_hook_synthesis",
                    },
                },
                0,
            )
        if role == "governor":
            return ({"allowed": True, "reason": "Pure reversible genotype mutation inside pipeline/n1_hook.py"}, 0)
        if role == "blind_pairwise_evaluator":
            payload = json.loads(usr_payload)
            a_str = str(payload.get("option_a", ""))
            b_str = str(payload.get("option_b", ""))
            a_clean = '"zero_slop": 1.0' in a_str and '"metric_upfront": 1.0' in a_str
            b_clean = '"zero_slop": 1.0' in b_str and '"metric_upfront": 1.0' in b_str
            if b_clean and not a_clean:
                return ({"winner": "B", "reason": "Option B front-loads exact engineering metrics with zero filler"}, 0)
            if a_clean and not b_clean:
                return ({"winner": "A", "reason": "Option A front-loads exact engineering metrics with zero filler"}, 0)
            return ({"winner": "TIE", "reason": "Equivalent proxy and hook quality"}, 0)
        return ({"outcome": "PASS", "evidence_uri": "shadow_replay", "sample_count": 5, "confidence": 0.95, "falsification_condition": "retention_3s drops"}, 0)

    return CallableModelAdapter(model_id="demo:deterministic-judge", fn=_fn)


def run_quickstart_demo(target_dir: str | None = None, use_live_llm: bool = False) -> int:
    from rsi_org.cli import main as cli_main

    owned_tmp = None
    if target_dir:
        base = Path(target_dir).expanduser().resolve()
        if base.exists():
            shutil.rmtree(base)
        base.mkdir(parents=True, exist_ok=True)
    else:
        owned_tmp = tempfile.TemporaryDirectory(prefix="rsi_org_demo_")
        base = Path(owned_tmp.name).resolve()

    try:
        repo_dir = base / "sample_pipeline"
        home_dir = base / "rsi_home"
        _scaffold_quickstart_repo(repo_dir)
        g0_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo_dir, text=True).strip()

        cli_main([
            "init-project",
            "--project-id", "quickstart-demo",
            "--purpose", "Deliver high-signal engineering release briefings with zero AI filler",
            "--home", str(home_dir),
        ])
        cli_main([
            "attach",
            "--project-id", "quickstart-demo",
            "--adapter", str(repo_dir / "ops" / "adapter.yaml"),
            "--home", str(home_dir),
        ])

        proj_dir = home_dir / "projects" / "quickstart-demo"
        expected_sha = (proj_dir / ".kernel_constitution.sha256").read_text(encoding="utf-8").strip()
        adapter = load_adapter_spec(proj_dir / "adapter.yaml")
        hub = load_hub_from_config(home_dir / "channels.yaml", home_dir / "inbox")

        if use_live_llm:
            auto_model = build_auto_model_adapter()
            model = _offline_demo_model() if auto_model.model_id == "builtin:idle-safe" else auto_model
        else:
            model = _offline_demo_model()

        ledger = LedgerDB(proj_dir / "ledger.sqlite")
        try:
            res = run_node_evolution_tick(
                org_project_dir=proj_dir,
                worktree_root=home_dir / "worktrees",
                adapter=adapter,
                ledger=ledger,
                hub=hub,
                driver=DriverAgent(model),
                evaluator=EvaluatorAgent(model),
                semantic_governor=SemanticGovernor(model),
                expected_constitution_sha256=expected_sha,
                pinned_node_id="N1_hook_synthesis",
                sync_workspace_head=True,
            )
        finally:
            ledger.close()

        g1_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo_dir, text=True).strip()
        diff_txt = subprocess.check_output(["git", "diff", f"{g0_sha}..{g1_sha}", "--", "pipeline/n1_hook.py"], cwd=repo_dir, text=True)

        print("=" * 68)
        print("RSI-Org Genotype Evolution Quickstart Demo")
        print("=" * 68)
        print(f"Model Adapter : {model.model_id}")
        print(f"Target Node   : N1_hook_synthesis (pipeline/n1_hook.py)")
        print(f"Fixtures      : 5 deterministic replay cases (OS read-only sandbox)")
        print(f"Genotype Hop  : G_0 ({g0_sha}) -> G_1 ({g1_sha}) [{res.status.value}]")
        print("-" * 68)
        print(diff_txt.strip())
        print("=" * 68)
        return 0 if res.status.value == "COMMITTED" else 1
    finally:
        if owned_tmp is not None:
            owned_tmp.cleanup()
