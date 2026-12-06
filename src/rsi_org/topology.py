from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import TYPE_CHECKING, Any
import yaml

from rsi_org.models import NorthStarStage
from rsi_org.sandbox import _matches_any

if TYPE_CHECKING:
    from rsi_org.agents import ModelAdapter

_SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "venvs",
    "node_modules",
    "output",
    "outputs",
    "dist",
    "build",
    "cache",
    ".rsi_staging",
}
_PHENOTYPE_EXTS = {
    ".mp4",
    ".mov",
    ".wav",
    ".m4a",
    ".mp3",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".sqlite",
    ".db",
}


@dataclass
class PipelineNodeSpec:
    node_id: str
    description: str
    source_files: list[str]
    stage_replay_cmd: str
    fast_proxies: list[str]
    online_metrics: list[str]
    upstream_nodes: list[str] = field(default_factory=list)


@dataclass
class PipelineTopology:
    project_id: str
    nodes: list[PipelineNodeSpec]
    fixtures: list[str] = field(default_factory=list)
    external_anchors_path: str | None = None
    north_star_stages: list[NorthStarStage] = field(default_factory=list)

    def get_node(self, node_id: str) -> PipelineNodeSpec:
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        raise KeyError(f"Unknown pipeline node_id: {node_id}")

    def validate(self) -> None:
        if not self.project_id.strip():
            raise ValueError("PipelineTopology requires non-empty project_id")
        if not self.nodes:
            raise ValueError("PipelineTopology requires at least one PipelineNodeSpec")

        seen: set[str] = set()
        for n in self.nodes:
            if not n.node_id.strip():
                raise ValueError("PipelineNodeSpec requires non-empty node_id")
            if n.node_id in seen:
                raise ValueError(f"Duplicate pipeline node_id: {n.node_id}")
            seen.add(n.node_id)
            if not n.source_files:
                raise ValueError(f"Node {n.node_id} requires non-empty source_files")
            if not n.stage_replay_cmd.strip():
                raise ValueError(f"Node {n.node_id} requires non-empty stage_replay_cmd")
            if not n.fast_proxies:
                raise ValueError(f"Node {n.node_id} requires non-empty fast_proxies")
            if not n.online_metrics:
                raise ValueError(f"Node {n.node_id} requires non-empty online_metrics")

        adj: dict[str, list[str]] = {n.node_id: list(n.upstream_nodes) for n in self.nodes}
        for nid, ups in adj.items():
            for u in ups:
                if u not in seen:
                    raise ValueError(f"Node {nid} references unknown upstream node {u!r}")

        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

        def _dfs(cur: str) -> None:
            st = state.get(cur, 0)
            if st == 1:
                raise ValueError(f"PipelineTopology contains a dependency cycle involving {cur!r}")
            if st == 2:
                return
            state[cur] = 1
            for dep in adj[cur]:
                _dfs(dep)
            state[cur] = 2

        for nid in adj:
            _dfs(nid)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PipelineTopology:
        nodes = [
            PipelineNodeSpec(
                node_id=str(item["node_id"]),
                description=str(item.get("description", "")),
                source_files=[str(s) for s in (item.get("source_files") or [])],
                stage_replay_cmd=str(item.get("stage_replay_cmd", "")),
                fast_proxies=[str(p) for p in (item.get("fast_proxies") or [])],
                online_metrics=[str(m) for m in (item.get("online_metrics") or [])],
                upstream_nodes=[str(u) for u in (item.get("upstream_nodes") or [])],
            )
            for item in (raw.get("nodes") or [])
        ]
        stages = [
            NorthStarStage(
                stage_id=str(st["stage_id"]),
                description=str(st.get("description", "")),
                metric_key=str(st["metric_key"]),
                threshold=float(st["threshold"]),
                window_size=int(st.get("window_size", 10)),
                min_hits=int(st.get("min_hits", 5)),
            )
            for st in (raw.get("north_star_stages") or [])
        ]
        topo = cls(
            project_id=str(raw.get("project_id", "")),
            nodes=nodes,
            fixtures=[str(f) for f in (raw.get("fixtures") or [])],
            external_anchors_path=(
                str(raw["external_anchors_path"]) if raw.get("external_anchors_path") else None
            ),
            north_star_stages=stages,
        )
        topo.validate()
        return topo

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> PipelineTopology:
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "fixtures": list(self.fixtures),
            "external_anchors_path": self.external_anchors_path,
            "north_star_stages": [asdict(s) for s in self.north_star_stages],
            "nodes": [asdict(n) for n in self.nodes],
        }

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False)


def _is_skipped_dir(name: str) -> bool:
    low = name.lower()
    return name in _SKIP_DIRS or low in _SKIP_DIRS or name.startswith(".")


def _scan_code_files(workspace: Path, exclude_globs: list[str] | None = None) -> list[Path]:
    found: list[Path] = []
    if (workspace / ".git").exists():
        raw = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=str(workspace),
        ).decode("utf-8", errors="replace")
        candidates = [workspace / rel for rel in sorted(set(raw.split("\0"))) if rel]
    else:
        candidates = list(sorted(workspace.rglob("*")))

    for root_item in candidates:
        if not root_item.exists() or not root_item.is_file():
            continue
        rel_str = str(root_item.relative_to(workspace))
        rel_parts = Path(rel_str).parts
        if any(_is_skipped_dir(part) for part in rel_parts[:-1]):
            continue
        if exclude_globs and _matches_any(rel_str, exclude_globs, ignore_case=True):
            continue
        if root_item.suffix.lower() in _PHENOTYPE_EXTS:
            continue
        if root_item.suffix in (".py", ".ts", ".js", ".mjs", ".sh") or (
            len(rel_parts) >= 2 and rel_parts[0] == "bin"
        ):
            found.append(root_item)
    return found


def _extract_python_local_refs(py_file: Path, stem_to_rel: dict[str, str]) -> list[str]:
    try:
        src = py_file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    refs: list[str] = []
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    tail = alias.name.split(".")[-1]
                    if tail in stem_to_rel:
                        refs.append(stem_to_rel[tail])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    tail = node.module.split(".")[-1]
                    if tail in stem_to_rel:
                        refs.append(stem_to_rel[tail])
                for alias in node.names:
                    if alias.name in stem_to_rel:
                        refs.append(stem_to_rel[alias.name])
    except SyntaxError:
        pass
    for stem, rel in stem_to_rel.items():
        if stem != py_file.stem and re.search(rf"\b{re.escape(stem)}(?:\.py)?\b", src):
            if rel not in refs:
                refs.append(rel)
    return refs


def _sanitize_node_id(rel_path: str) -> str:
    stem = Path(rel_path).stem
    clean = re.sub(r"[^a-zA-Z0-9_]+", "_", stem).strip("_").lower()
    return f"node_{clean or 'unit'}"


def discover_pipeline_topology(
    workspace_path: Path,
    project_id: str,
    model: ModelAdapter | None = None,
    exclude_globs: list[str] | None = None,
) -> tuple[PipelineTopology, dict[str, Any], int]:
    """Scan any repository to synthesize an initial genotype PipelineTopology and stepped North-Star draft."""
    ws = Path(workspace_path).resolve()
    code_files = _scan_code_files(ws, exclude_globs=exclude_globs)
    rels = [str(p.relative_to(ws)) for p in code_files]
    stem_to_rel = {Path(r).stem: r for r in rels}

    raw_deps: dict[str, list[str]] = {}
    for p in code_files:
        rel = str(p.relative_to(ws))
        raw_deps[rel] = [d for d in _extract_python_local_refs(p, stem_to_rel) if d != rel]

    # Break any mutual import cycles deterministically by topological ordering on file index
    rel_index = {r: idx for idx, r in enumerate(rels)}
    nodes: list[PipelineNodeSpec] = []
    rel_to_nid = {r: _sanitize_node_id(r) for r in rels}
    used_nids: set[str] = set()
    for r in rels:
        base_nid = rel_to_nid[r]
        nid = base_nid
        suffix = 2
        while nid in used_nids:
            nid = f"{base_nid}_{suffix}"
            suffix += 1
        used_nids.add(nid)
        rel_to_nid[r] = nid

    for r in rels:
        nid = rel_to_nid[r]
        safe_ups = [
            rel_to_nid[d]
            for d in raw_deps.get(r, [])
            if rel_index.get(d, 10**9) < rel_index[r]
        ]
        low = r.lower()
        if any(k in low for k in ("gate", "lint", "qa", "audit", "critic", "score")):
            role_desc = f"Quality & verification gate module ({r})"
            proxies = ["syntax_and_import_ok", "gate_precision"]
            online = ["first_pass_yield", "north_star_hit_rate"]
        elif any(k in low for k in ("funnel", "ingest", "source", "radar", "search")):
            role_desc = f"Upstream discovery & candidate selection module ({r})"
            proxies = ["syntax_and_import_ok", "candidate_signal_density"]
            online = ["north_star_hit_rate", "primary_conversion_rate"]
        else:
            role_desc = f"Pipeline production & orchestration stage ({r})"
            proxies = ["syntax_and_import_ok", "stage_output_quality"]
            online = ["retention_or_completion_rate", "north_star_hit_rate"]

        nodes.append(
            PipelineNodeSpec(
                node_id=nid,
                description=role_desc,
                source_files=[r],
                stage_replay_cmd=f"{sys.executable} -m py_compile {r}",
                fast_proxies=proxies,
                online_metrics=online,
                upstream_nodes=safe_ups,
            )
        )

    if not nodes:
        nodes.append(
            PipelineNodeSpec(
                node_id="node_pipeline_root",
                description="Pipeline root genotype unit",
                source_files=["**"],
                stage_replay_cmd="true",
                fast_proxies=["smoke_ok"],
                online_metrics=["north_star_hit_rate"],
            )
        )

    default_stages = [
        NorthStarStage(
            stage_id="stage_1_baseline_breakout",
            description="Lift rolling 10-task breakout hit rate from baseline to >= 50%",
            metric_key="breakout_tier1_hit",
            threshold=1.0,
            window_size=10,
            min_hits=5,
        ),
        NorthStarStage(
            stage_id="stage_2_scale_winners",
            description="Achieve >= 30% tier-2 high-impact hit rate across rolling 10 tasks",
            metric_key="breakout_tier2_hit",
            threshold=1.0,
            window_size=10,
            min_hits=3,
        ),
        NorthStarStage(
            stage_id="stage_3_top_decile",
            description="Sustain top-1% flagship hits while maintaining zero guardrail violations",
            metric_key="breakout_tier3_hit",
            threshold=1.0,
            window_size=10,
            min_hits=1,
        ),
    ]

    topo = PipelineTopology(
        project_id=project_id,
        nodes=nodes,
        fixtures=[],
        external_anchors_path=None,
        north_star_stages=default_stages,
    )
    tokens_used = 0

    if model is not None:
        sys_prompt = (
            "You are the RSI-Org Topology Architect. Given a scanned repository file graph, "
            "group related files into 3-7 clean acyclic pipeline nodes and propose stepped North-Star stages."
        )
        usr_payload = json.dumps(
            {"project_id": project_id, "scanned_files": rels, "dependencies": raw_deps},
            ensure_ascii=False,
        )
        raw_resp, tokens_used = model.complete_json("topology_discover", sys_prompt, usr_payload)
        if isinstance(raw_resp.get("nodes"), list) and raw_resp["nodes"]:
            try:
                candidate = PipelineTopology.from_dict(
                    {
                        "project_id": project_id,
                        "fixtures": raw_resp.get("fixtures") or [],
                        "external_anchors_path": raw_resp.get("external_anchors_path"),
                        "north_star_stages": raw_resp.get("north_star_stages")
                        or [asdict(s) for s in default_stages],
                        "nodes": raw_resp["nodes"],
                    }
                )
                topo = candidate
            except (KeyError, TypeError, ValueError):
                pass

    topo.validate()
    purpose_draft = {
        "version": 1,
        "project_id": project_id,
        "mutation_principle": "genotype_only_never_touch_phenotype",
        "active_stage_id": topo.north_star_stages[0].stage_id if topo.north_star_stages else "stage_1",
        "north_star_stages": [asdict(s) for s in topo.north_star_stages],
    }
    return topo, purpose_draft, tokens_used
