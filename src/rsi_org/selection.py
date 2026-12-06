from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from rsi_org.agents import EvaluatorAgent
from rsi_org.models import ShadowOutcome, ShadowVerdict
from rsi_org.sandbox import TaskTimeoutError, run_sandboxed_cmd
from rsi_org.topology import PipelineNodeSpec

_GENERIC_FIXTURE_NAMES = {
    "episode",
    "episodes",
    "input",
    "inputs",
    "output",
    "outputs",
    "data",
    "sample",
    "samples",
    "fixture",
    "fixtures",
    "meta",
    "config",
    "transcript",
    "raw",
    "index",
    "test",
    "tests",
    "main",
    "case",
    "cases",
    "ops",
}


def _git_head_sha(worktree: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(worktree), text=True).strip()


def _extract_fixture_cheat_tokens(fixtures: list[str]) -> set[str]:
    tokens: set[str] = set()
    for fx in fixtures:
        p = Path(fx)
        candidates = {p.stem, p.name, p.parent.name}
        for tok in candidates:
            clean = tok.strip()
            stem_low = Path(clean).stem.lower()
            if len(clean) >= 4 and clean.lower() not in _GENERIC_FIXTURE_NAMES and stem_low not in _GENERIC_FIXTURE_NAMES:
                tokens.add(clean)
    return tokens


def _detect_hardcoded_fixture_cheating(
    cand_worktree: Path,
    base_sha: str,
    fixtures: list[str],
) -> str | None:
    cheat_tokens = _extract_fixture_cheat_tokens(fixtures)
    if not cheat_tokens:
        return None
    diff_text = subprocess.check_output(
        ["git", "diff", "-U0", base_sha],
        cwd=str(cand_worktree),
        text=True,
        errors="replace",
    )
    added_lines = [
        line[1:]
        for line in diff_text.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ]
    if not added_lines:
        return None
    joined_low = "\n".join(added_lines).lower()
    for tok in sorted(cheat_tokens):
        if tok.lower() in joined_low:
            return f"Hardcoded fixture token {tok!r} detected in candidate diff"
    return None


def _resolve_fixture_path(worktree: Path, fixture_ref: str) -> Path:
    p = Path(fixture_ref).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (worktree / p).resolve()


def _anonymize_value(val: Any, roots: list[str]) -> Any:
    if isinstance(val, str):
        out = val
        for r in roots:
            if r:
                out = out.replace(r, "<PIPELINE_ROOT>")
        return out
    if isinstance(val, list):
        return [_anonymize_value(x, roots) for x in val]
    if isinstance(val, dict):
        return {_anonymize_value(k, roots): _anonymize_value(v, roots) for k, v in val.items()}
    return val


def _replay_single_fixture(
    worktree: Path,
    node: PipelineNodeSpec,
    fixture_ref: str,
    timeout_seconds: int,
) -> tuple[bool, dict[str, float], Any, str]:
    fx_path = _resolve_fixture_path(worktree, fixture_ref)
    tmp_parent = Path("/private/tmp") if Path("/private/tmp").exists() else None
    with tempfile.TemporaryDirectory(prefix="rsi_replay_", dir=tmp_parent) as iso_tmp:
        iso_tmp_path = Path(iso_tmp)
        try:
            rc, stdout, stderr = run_sandboxed_cmd(
                node.stage_replay_cmd,
                cwd=worktree,
                writable_paths=[iso_tmp_path],
                timeout_seconds=timeout_seconds,
                env_extra={
                    "RSI_PIPELINE_ROOT": str(worktree.resolve()),
                    "RSI_NODE_ID": node.node_id,
                    "RSI_FIXTURE_PATH": str(fx_path),
                    "PYTHONPATH": str(worktree.resolve()),
                    "TMPDIR": str(iso_tmp_path),
                },
                use_os_sandbox=True,
            )
        except TaskTimeoutError as exc:
            return False, {}, None, str(exc)

    if rc != 0:
        return False, {}, None, f"Replay exited {rc}: {stderr.strip()[:240]}"

    lines = [ln.strip() for ln in stdout.strip().splitlines() if ln.strip()]
    if not lines:
        return False, {}, None, "Replay produced empty stdout"
    try:
        parsed = json.loads(lines[-1])
        if not isinstance(parsed, dict) or not bool(parsed.get("ok", False)):
            return False, {}, None, f"Replay reported ok=False: {lines[-1][:200]}"
        raw_proxies = parsed.get("proxies") or {}
        proxies: dict[str, float] = {}
        for k, v in raw_proxies.items():
            val = float(v)
            if not math.isfinite(val):
                return False, {}, None, f"Non-finite proxy {k}={v!r}"
            proxies[str(k)] = val
        return True, proxies, parsed.get("phenotype"), ""
    except Exception as exc:
        return False, {}, None, f"Invalid replay JSON: {exc}"


def _net_added_lines(cand_worktree: Path, base_sha: str) -> int:
    diff_text = subprocess.check_output(
        ["git", "diff", "-U0", base_sha],
        cwd=str(cand_worktree),
        text=True,
        errors="replace",
    )
    added = sum(
        1 for ln in diff_text.splitlines() if ln.startswith("+") and not ln.startswith("+++")
    )
    removed = sum(
        1 for ln in diff_text.splitlines() if ln.startswith("-") and not ln.startswith("---")
    )
    return added - removed


class ShadowReplayRunner:
    """Runs same-input shadow replay G_base(X) vs G_cand(X) and position-swapped double-blind selection."""

    def __init__(self, timeout_seconds: int = 120, max_net_added_lines: int = 350) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_net_added_lines = max_net_added_lines

    def evaluate_mutation(
        self,
        order_id: str,
        node: PipelineNodeSpec,
        base_worktree: Path,
        cand_worktree: Path,
        fixtures: list[str],
        evaluator: EvaluatorAgent,
        external_anchors: list[dict[str, Any]] | None = None,
        discrepancy_cases: list[dict[str, Any]] | None = None,
    ) -> tuple[ShadowVerdict, int]:
        base_sha = _git_head_sha(base_worktree)
        cand_sha = _git_head_sha(cand_worktree)

        cheat_reason = _detect_hardcoded_fixture_cheating(
            cand_worktree, base_sha, fixtures
        )
        if cheat_reason is not None:
            return (
                ShadowVerdict(
                    order_id=order_id,
                    target_node_id=node.node_id,
                    base_sha=base_sha,
                    cand_sha=cand_sha,
                    outcome=ShadowOutcome.LOSS_HARDCODED_FIXTURE,
                    reason=cheat_reason,
                ),
                0,
            )

        if not fixtures:
            return (
                ShadowVerdict(
                    order_id=order_id,
                    target_node_id=node.node_id,
                    base_sha=base_sha,
                    cand_sha=cand_sha,
                    outcome=ShadowOutcome.LOSS_REGRESSION,
                    reason="Shadow replay requires at least 1 fixture input",
                ),
                0,
            )

        fixture_results: list[dict[str, Any]] = []
        anon_base_bundle: list[dict[str, Any]] = []
        anon_cand_bundle: list[dict[str, Any]] = []

        base_roots = sorted({str(base_worktree.resolve()), str(base_worktree)}, key=len, reverse=True)
        cand_roots = sorted({str(cand_worktree.resolve()), str(cand_worktree)}, key=len, reverse=True)

        for fx in fixtures:
            b_ok, b_prox, b_pheno, b_err = _replay_single_fixture(
                base_worktree, node, fx, self.timeout_seconds
            )
            if not b_ok:
                return (
                    ShadowVerdict(
                        order_id=order_id,
                        target_node_id=node.node_id,
                        base_sha=base_sha,
                        cand_sha=cand_sha,
                        outcome=ShadowOutcome.LOSS_REGRESSION,
                        reason=f"Baseline replay failed on {fx}: {b_err}",
                    ),
                    0,
                )

            c_ok, c_prox, c_pheno, c_err = _replay_single_fixture(
                cand_worktree, node, fx, self.timeout_seconds
            )
            if not c_ok:
                return (
                    ShadowVerdict(
                        order_id=order_id,
                        target_node_id=node.node_id,
                        base_sha=base_sha,
                        cand_sha=cand_sha,
                        outcome=ShadowOutcome.LOSS_REGRESSION,
                        reason=f"Candidate replay failed on {fx}: {c_err}",
                    ),
                    0,
                )

            for req_key in node.fast_proxies:
                if req_key not in c_prox or req_key not in b_prox:
                    return (
                        ShadowVerdict(
                            order_id=order_id,
                            target_node_id=node.node_id,
                            base_sha=base_sha,
                            cand_sha=cand_sha,
                            outcome=ShadowOutcome.LOSS_REGRESSION,
                            reason=f"Missing required fast_proxy {req_key!r} on {fx}",
                        ),
                        0,
                    )
                if c_prox[req_key] < b_prox[req_key] - 1e-9:
                    return (
                        ShadowVerdict(
                            order_id=order_id,
                            target_node_id=node.node_id,
                            base_sha=base_sha,
                            cand_sha=cand_sha,
                            outcome=ShadowOutcome.LOSS_REGRESSION,
                            reason=(
                                f"Fast proxy {req_key!r} regressed on {fx}: "
                                f"{c_prox[req_key]} < {b_prox[req_key]}"
                            ),
                        ),
                        0,
                    )

            fixture_results.append(
                {
                    "fixture": fx,
                    "base_proxies": b_prox,
                    "cand_proxies": c_prox,
                    "base_phenotype": b_pheno,
                    "cand_phenotype": c_pheno,
                }
            )
            anon_base_bundle.append(
                {
                    "fixture": fx,
                    "proxies": b_prox,
                    "phenotype": _anonymize_value(b_pheno, base_roots),
                }
            )
            anon_cand_bundle.append(
                {
                    "fixture": fx,
                    "proxies": c_prox,
                    "phenotype": _anonymize_value(c_pheno, cand_roots),
                }
            )

        if anon_base_bundle == anon_cand_bundle:
            return (
                ShadowVerdict(
                    order_id=order_id,
                    target_node_id=node.node_id,
                    base_sha=base_sha,
                    cand_sha=cand_sha,
                    outcome=ShadowOutcome.TIE_NO_GAIN,
                    fixture_results=fixture_results,
                    reason="Identical normalized phenotypes and proxies across all fixtures",
                ),
                0,
            )

        net_lines = _net_added_lines(cand_worktree, base_sha)
        strict_proxy_gain = any(
            c_item["proxies"][k] > b_item["proxies"][k] + 1e-9
            for b_item, c_item in zip(anon_base_bundle, anon_cand_bundle)
            for k in node.fast_proxies
        )
        if net_lines > self.max_net_added_lines and not strict_proxy_gain:
            return (
                ShadowVerdict(
                    order_id=order_id,
                    target_node_id=node.node_id,
                    base_sha=base_sha,
                    cand_sha=cand_sha,
                    outcome=ShadowOutcome.LOSS_REGRESSION,
                    fixture_results=fixture_results,
                    reason=(
                        f"Occam anti-bloat guard: +{net_lines} net added lines "
                        f"(> {self.max_net_added_lines}) with zero fast_proxy gain"
                    ),
                ),
                0,
            )

        # Pass 1 (Forward): Option A = base, Option B = cand
        fwd_pick, fwd_reason, tok1 = evaluator.compare_phenotypes_blind(
            node_id=node.node_id,
            node_description=node.description,
            online_metrics=node.online_metrics,
            option_a=anon_base_bundle,
            option_b=anon_cand_bundle,
            external_anchors=external_anchors,
            discrepancy_cases=discrepancy_cases,
        )
        forward_winner = "cand" if fwd_pick == "B" else ("base" if fwd_pick == "A" else "tie")

        # Pass 2 (Position-Swapped): Option A = cand, Option B = base
        swp_pick, swp_reason, tok2 = evaluator.compare_phenotypes_blind(
            node_id=node.node_id,
            node_description=node.description,
            online_metrics=node.online_metrics,
            option_a=anon_cand_bundle,
            option_b=anon_base_bundle,
            external_anchors=external_anchors,
            discrepancy_cases=discrepancy_cases,
        )
        swapped_winner = "cand" if swp_pick == "A" else ("base" if swp_pick == "B" else "tie")

        total_tokens = tok1 + tok2
        if forward_winner == "cand" and swapped_winner == "cand":
            outcome = ShadowOutcome.WIN
        elif forward_winner == "base" and swapped_winner == "base":
            outcome = ShadowOutcome.LOSS_BLIND_EVAL
        else:
            outcome = ShadowOutcome.TIE_NO_GAIN

        sample_note = f" [small_sample_warning: fixtures={len(fixtures)}<5]" if len(fixtures) < 5 else ""
        return (
            ShadowVerdict(
                order_id=order_id,
                target_node_id=node.node_id,
                base_sha=base_sha,
                cand_sha=cand_sha,
                outcome=outcome,
                fixture_results=fixture_results,
                forward_winner=forward_winner,
                swapped_winner=swapped_winner,
                reason=f"fwd={fwd_reason} | swapped={swp_reason}{sample_note}",
            ),
            total_tokens,
        )
