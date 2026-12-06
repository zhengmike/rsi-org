from __future__ import annotations

from pathlib import Path
import pytest
import yaml

from rsi_org.models import NorthStarStage
from rsi_org.sandbox import check_work_order_scope, load_adapter_spec
from rsi_org.topology import (
    PipelineNodeSpec,
    PipelineTopology,
    discover_pipeline_topology,
)


def test_phenotype_globs_override_even_wildcard_allowed_globs() -> None:
    touched = [
        "tools/topic_funnel.py",
        "output/EP228/video.mp4",
        "ep228-work/episode.json",
    ]
    violations = check_work_order_scope(
        touched_paths=touched,
        allowed_globs=["**"],
        excluded_globs=[],
        genotype_globs=["tools/**", "bin/**", "ops/**"],
        phenotype_globs=["output/**", "ep*/**", "*.mp4"],
    )
    assert violations == ["output/EP228/video.mp4", "ep228-work/episode.json"]


def test_target_node_source_files_restrict_cross_node_edits() -> None:
    touched = [
        "tools/topic_funnel.py",
        "tools/style_engine.py",
    ]
    violations = check_work_order_scope(
        touched_paths=touched,
        allowed_globs=["tools/**"],
        excluded_globs=[],
        genotype_globs=["tools/**", "bin/**"],
        phenotype_globs=["output/**"],
        node_source_globs=["tools/topic_funnel.py"],
    )
    assert violations == ["tools/style_engine.py"]


def test_pipeline_topology_rejects_cycles_and_missing_fields(tmp_path: Path) -> None:
    cyclic_yaml = tmp_path / "cyclic_map.yaml"
    cyclic_yaml.write_text(
        yaml.safe_dump(
            {
                "project_id": "demo",
                "fixtures": ["fixtures/sample1.json"],
                "nodes": [
                    {
                        "node_id": "n1",
                        "description": "stage 1",
                        "source_files": ["src/n1.py"],
                        "stage_replay_cmd": "python3 replay.py --node n1",
                        "fast_proxies": ["latency_ok"],
                        "online_metrics": ["retention_3s"],
                        "upstream_nodes": ["n2"],
                    },
                    {
                        "node_id": "n2",
                        "description": "stage 2",
                        "source_files": ["src/n2.py"],
                        "stage_replay_cmd": "python3 replay.py --node n2",
                        "fast_proxies": ["density"],
                        "online_metrics": ["full_play_rate"],
                        "upstream_nodes": ["n1"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cycle"):
        PipelineTopology.from_yaml(cyclic_yaml)


def test_adapter_spec_loads_genotype_and_phenotype_globs(tmp_path: Path) -> None:
    pmap = tmp_path / "pipeline_map.yaml"
    pmap.write_text("project_id: demo\nfixtures: []\nnodes: []\n", encoding="utf-8")
    adapter_file = tmp_path / "adapter.yaml"
    adapter_file.write_text(
        yaml.safe_dump(
            {
                "project_id": "demo",
                "workspace_path": str(tmp_path),
                "genotype_globs": ["src/**", "tools/**"],
                "phenotype_globs": ["output/**", "dist/**"],
                "pipeline_map_path": "pipeline_map.yaml",
                "executor": {"dispatch_cmd": "echo ok"},
            }
        ),
        encoding="utf-8",
    )
    spec = load_adapter_spec(adapter_file)
    assert spec.genotype_globs == ["src/**", "tools/**"]
    assert spec.phenotype_globs == ["output/**", "dist/**"]
    assert spec.pipeline_map_path == pmap.resolve()


def test_discover_pipeline_topology_scans_generic_repo(tmp_path: Path) -> None:
    (tmp_path / "bin").mkdir()
    (tmp_path / "tools").mkdir()
    (tmp_path / "output" / "run_001").mkdir(parents=True)
    (tmp_path / "output" / "run_001" / "artifact.mp4").write_bytes(b"fake")

    (tmp_path / "tools" / "ingest.py").write_text(
        "def ingest(raw):\n    return {'items': raw}\n",
        encoding="utf-8",
    )
    (tmp_path / "tools" / "ranker.py").write_text(
        "from tools import ingest\ndef rank(x):\n    return ingest.ingest(x)\n",
        encoding="utf-8",
    )
    (tmp_path / "tools" / "qa_gate.py").write_text(
        "def check_gate(x):\n    return True\n",
        encoding="utf-8",
    )
    (tmp_path / "bin" / "pipeline_runner.py").write_text(
        "from tools import ranker, qa_gate\ndef main():\n    pass\n",
        encoding="utf-8",
    )

    topo, purpose_draft, tokens = discover_pipeline_topology(tmp_path, project_id="generic-proj")
    assert tokens == 0
    topo.validate()
    assert topo.project_id == "generic-proj"
    assert len(topo.nodes) >= 3
    all_sources = {s for n in topo.nodes for s in n.source_files}
    assert "tools/ingest.py" in all_sources
    assert "tools/ranker.py" in all_sources
    # Phenotype output directory must NEVER be discovered as a genotype source node
    assert all(not s.startswith("output/") for s in all_sources)
    assert "north_star_stages" in purpose_draft
    assert len(purpose_draft["north_star_stages"]) >= 2
    assert isinstance(topo.north_star_stages[0], NorthStarStage)
    assert isinstance(topo.nodes[0], PipelineNodeSpec)
