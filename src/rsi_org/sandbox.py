from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Literal
import yaml

from rsi_org.constitution import wrap_untrusted_data
from rsi_org.ledger import LedgerDB
from rsi_org.models import Constitution


class TaskTimeoutError(RuntimeError):
    """Raised when a sandboxed subprocess exceeds timeout_seconds."""


class UnauthorizedGateActionError(PermissionError):
    """Raised when attempting to execute a C3 gated action without a valid one-time token."""


@dataclass
class SignalProbe:
    name: str
    cmd: str
    min_maturity_hours: int = 0


@dataclass
class AdapterSpec:
    project_id: str
    workspace_path: Path
    fast_signals: list[SignalProbe] = field(default_factory=list)
    slow_signals: list[SignalProbe] = field(default_factory=list)
    dispatch_cmd: str = ""
    rollback_cmd: str = "git revert --no-edit"
    canary_mode: Literal["offline_replay", "quota_split"] = "offline_replay"
    gated_actions: dict[str, str] = field(default_factory=dict)
    genotype_globs: list[str] = field(default_factory=list)
    phenotype_globs: list[str] = field(default_factory=list)
    pipeline_map_path: Path | None = None


def load_adapter_spec(yaml_path: Path) -> AdapterSpec:
    raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
    signals = raw.get("signals") or {}
    fast = [
        SignalProbe(
            name=str(item["name"]),
            cmd=str(item["cmd"]),
            min_maturity_hours=int(item.get("min_maturity_hours", 0)),
        )
        for item in (signals.get("fast") or [])
    ]
    slow = [
        SignalProbe(
            name=str(item["name"]),
            cmd=str(item["cmd"]),
            min_maturity_hours=int(item.get("min_maturity_hours", 72)),
        )
        for item in (signals.get("slow") or [])
    ]
    executor = raw.get("executor") or {}
    canary_mode = str(executor.get("canary_mode", "offline_replay"))
    if canary_mode not in ("offline_replay", "quota_split"):
        raise ValueError(f"Unsupported canary_mode: {canary_mode}")
    ws_path = Path(os.path.expanduser(str(raw["workspace_path"]))).resolve()
    pmap_raw = raw.get("pipeline_map_path")
    pmap_resolved: Path | None = None
    if pmap_raw:
        p_cand = Path(os.path.expanduser(str(pmap_raw)))
        if p_cand.is_absolute():
            pmap_resolved = p_cand.resolve()
        else:
            rel_to_yaml = (Path(yaml_path).resolve().parent / p_cand).resolve()
            rel_to_ws = (ws_path / p_cand).resolve()
            pmap_resolved = rel_to_yaml if rel_to_yaml.exists() else rel_to_ws
    return AdapterSpec(
        project_id=str(raw["project_id"]),
        workspace_path=ws_path,
        fast_signals=fast,
        slow_signals=slow,
        dispatch_cmd=str(executor.get("dispatch_cmd", "")),
        rollback_cmd=str(executor.get("rollback_cmd", "git revert --no-edit")),
        canary_mode=canary_mode,  # type: ignore[arg-type]
        gated_actions={str(k): str(v) for k, v in (raw.get("gated_actions") or {}).items()},
        genotype_globs=[str(g) for g in (raw.get("genotype_globs") or [])],
        phenotype_globs=[str(g) for g in (raw.get("phenotype_globs") or [])],
        pipeline_map_path=pmap_resolved,
    )


def _is_git_repo(path: Path) -> bool:
    if not path.exists():
        return False
    probe = subprocess.run(
        ["git", "rev-parse", "--git-dir"],
        cwd=str(path),
        capture_output=True,
    )
    return probe.returncode == 0


def ensure_isolated_worktree(repo_path: Path, worktree_path: Path, branch_name: str) -> Path:
    repo = Path(repo_path).resolve()
    wt = Path(worktree_path).resolve()
    if (wt / ".git").exists():
        return wt
    wt.parent.mkdir(parents=True, exist_ok=True)

    if not _is_git_repo(repo):
        # Shadow git staging workspace for non-git content directories (never mutates repo_path)
        wt.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-b", branch_name], cwd=wt, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "rsi-org@local"], cwd=wt, check=True)
        subprocess.run(["git", "config", "user.name", "RSI-Org"], cwd=wt, check=True)
        (wt / ".rsi_shadow_source").write_text(f"{repo}\n", encoding="utf-8")
        subprocess.run(["git", "add", ".rsi_shadow_source"], cwd=wt, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "chore: shadow worktree init"], cwd=wt, check=True, capture_output=True)
        return wt

    branch_check = subprocess.run(
        ["git", "show-ref", "--verify", "--quiet", f"refs/heads/{branch_name}"],
        cwd=repo,
    )
    if branch_check.returncode == 0:
        cmd = ["git", "worktree", "add", str(wt), branch_name]
    else:
        cmd = ["git", "worktree", "add", "-b", branch_name, str(wt)]
    subprocess.run(cmd, cwd=repo, check=True, capture_output=True, text=True)
    return wt


@lru_cache(maxsize=1)
def can_use_macos_seatbelt() -> bool:
    if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists():
        return False
    probe = subprocess.run(
        ["/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)", "/usr/bin/true"],
        capture_output=True,
    )
    return probe.returncode == 0


@lru_cache(maxsize=1)
def can_use_linux_bwrap() -> bool:
    if not sys.platform.startswith("linux") or not shutil.which("bwrap"):
        return False
    true_bin = shutil.which("true") or "/bin/true"
    probe = subprocess.run(
        ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--", true_bin],
        capture_output=True,
    )
    return probe.returncode == 0


def _sbpl_escape(path_str: str) -> str:
    return path_str.replace("\\", "\\\\").replace('"', '\\"')


def _build_seatbelt_profile(writable_paths: list[Path]) -> str:
    allowed = {"/dev", "/tmp", "/private/tmp"}
    denied_clauses: list[str] = []
    for p in writable_paths:
        resolved = Path(p).resolve()
        expanded = Path(p).expanduser()
        allowed.add(str(resolved))
        allowed.add(str(expanded))
        if resolved.name == ".git" and resolved.is_dir():
            for variant in {resolved, expanded}:
                denied_clauses.append(f'(subpath "{_sbpl_escape(str(variant / "hooks"))}")')
                denied_clauses.append(f'(literal "{_sbpl_escape(str(variant / "config"))}")')

    subpaths = " ".join(f'(subpath "{_sbpl_escape(p)}")' for p in sorted(allowed))
    profile = f"(version 1)\n(allow default)\n(deny file-write*)\n(allow file-write* {subpaths})\n"
    if denied_clauses:
        profile += f"(deny file-write* {' '.join(sorted(set(denied_clauses)))})\n"
    return profile


def _wrap_os_sandbox(
    base_argv: list[str],
    writable_paths: list[Path],
    use_os_sandbox: bool,
    cwd: Path | None = None,
) -> list[str]:
    if not use_os_sandbox:
        return base_argv
    if can_use_macos_seatbelt():
        profile = _build_seatbelt_profile(writable_paths)
        return ["/usr/bin/sandbox-exec", "-p", profile, *base_argv]
    if sys.platform.startswith("linux") and can_use_linux_bwrap():
        bwrap_cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
        for p in writable_paths:
            rp = Path(p).resolve()
            if not rp.exists():
                continue
            bwrap_cmd.extend(["--bind", str(rp), str(rp)])
            if rp.name == ".git" and rp.is_dir():
                hooks = rp / "hooks"
                cfg = rp / "config"
                if hooks.exists():
                    bwrap_cmd.extend(["--ro-bind", str(hooks), str(hooks)])
                if cfg.exists():
                    bwrap_cmd.extend(["--ro-bind", str(cfg), str(cfg)])
        if cwd is not None:
            bwrap_cmd.extend(["--chdir", str(Path(cwd).resolve())])
        bwrap_cmd.extend(["--", *base_argv])
        return bwrap_cmd
    return base_argv


def run_sandboxed_cmd(
    cmd: str | list[str],
    cwd: Path,
    writable_paths: list[Path],
    timeout_seconds: int,
    env_extra: dict[str, str] | None = None,
    use_os_sandbox: bool = True,
    stdin_data: str | None = None,
) -> tuple[int, str, str]:
    base_argv = ["/bin/sh", "-c", cmd] if isinstance(cmd, str) else list(cmd)
    env = os.environ.copy()
    effective_writable = list(writable_paths)
    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if use_os_sandbox and can_use_macos_seatbelt():
        env["TMPDIR"] = "/private/tmp"
    elif (
        use_os_sandbox
        and sys.platform.startswith("linux")
        and can_use_linux_bwrap()
        and "TMPDIR" not in (env_extra or {})
    ):
        tmp_ctx = tempfile.TemporaryDirectory(prefix="rsi_bwrap_tmp_")
        effective_writable.append(Path(tmp_ctx.name))
        env["TMPDIR"] = tmp_ctx.name
    if env_extra:
        env.update(env_extra)

    try:
        full_argv = _wrap_os_sandbox(
            base_argv, effective_writable, use_os_sandbox=use_os_sandbox, cwd=cwd
        )
        proc = subprocess.Popen(
            full_argv,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.PIPE if stdin_data is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(input=stdin_data, timeout=timeout_seconds)
            return proc.returncode, stdout, stderr
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            time.sleep(0.2)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            proc.communicate()
            raise TaskTimeoutError(f"Command timed out after {timeout_seconds}s: {cmd}") from exc
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def collect_git_touched_paths(
    worktree_path: Path,
    base_ref: str = "HEAD~1",
    include_ignored_globs: list[str] | None = None,
) -> list[str]:
    paths: list[str] = []

    def _add(p: str) -> None:
        if p and p not in paths:
            paths.append(p)

    # 1. All committed or staged/unstaged diffs relative to base_ref (-z prevents quoting & splits renames)
    diff_raw = subprocess.check_output(
        ["git", "diff", "--name-status", "-z", base_ref],
        cwd=str(worktree_path),
    ).decode("utf-8", errors="replace")
    tokens = diff_raw.split("\0")
    idx = 0
    while idx < len(tokens) and tokens[idx]:
        status = tokens[idx]
        idx += 1
        if status.startswith(("R", "C")):
            if idx < len(tokens):
                _add(tokens[idx])
                idx += 1
            if idx < len(tokens):
                _add(tokens[idx])
                idx += 1
        else:
            if idx < len(tokens):
                _add(tokens[idx])
                idx += 1

    # 2. Staged + untracked individual files (-uall -z expands new subdirectories & staged renames)
    status_raw = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "-z", "-uall"],
        cwd=str(worktree_path),
    ).decode("utf-8", errors="replace")
    stokens = status_raw.split("\0")
    sidx = 0
    while sidx < len(stokens) and stokens[sidx]:
        entry = stokens[sidx]
        sidx += 1
        xy = entry[:2]
        first_path = entry[3:]
        _add(first_path)
        if "R" in xy or "C" in xy:
            if sidx < len(stokens):
                _add(stokens[sidx])
                sidx += 1

    if include_ignored_globs:
        ign_raw = subprocess.check_output(
            ["git", "ls-files", "--others", "--ignored", "--exclude-standard", "-z"],
            cwd=str(worktree_path),
        ).decode("utf-8", errors="replace")
        for ig in ign_raw.split("\0"):
            if ig and _matches_any(ig, include_ignored_globs, ignore_case=True):
                _add(ig)

    return paths


def _strip_dot_slash(s: str) -> str:
    out = s
    while out.startswith("./"):
        out = out[2:]
    return out


def _glob_to_regex(pattern: str, ignore_case: bool = False) -> re.Pattern[str]:
    norm = _strip_dot_slash(pattern.strip())
    out: list[str] = [r"\A"]
    i = 0
    while i < len(norm):
        if norm[i : i + 3] == "**/":
            out.append("(?:.+/)?")
            i += 3
        elif norm[i : i + 2] == "**":
            out.append(".*")
            i += 2
        elif norm[i] == "*":
            out.append("[^/]*")
            i += 1
        elif norm[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(norm[i]))
            i += 1
    out.append(r"\Z")
    flags = re.DOTALL | (re.IGNORECASE if ignore_case else 0)
    return re.compile("".join(out), flags)


def _matches_any(path: str, globs: list[str], ignore_case: bool = False) -> bool:
    clean = _strip_dot_slash(path)
    return any(_glob_to_regex(g, ignore_case=ignore_case).match(clean) is not None for g in globs)


def check_work_order_scope(
    touched_paths: list[str],
    allowed_globs: list[str],
    excluded_globs: list[str],
    genotype_globs: list[str] | None = None,
    phenotype_globs: list[str] | None = None,
    node_source_globs: list[str] | None = None,
) -> list[str]:
    violations: list[str] = []
    for p in touched_paths:
        if phenotype_globs and _matches_any(p, phenotype_globs, ignore_case=True):
            violations.append(p)
            continue
        if genotype_globs and not _matches_any(p, genotype_globs):
            violations.append(p)
            continue
        if node_source_globs is not None and not _matches_any(p, node_source_globs):
            violations.append(p)
            continue
        if _matches_any(p, excluded_globs, ignore_case=True) or not _matches_any(p, allowed_globs):
            violations.append(p)
    return violations


def run_fast_signals(adapter: AdapterSpec, cwd: Path, timeout_seconds: int) -> str:
    chunks: list[str] = []
    for probe in adapter.fast_signals:
        rc, out, err = run_sandboxed_cmd(
            probe.cmd,
            cwd=cwd,
            writable_paths=[cwd],
            timeout_seconds=timeout_seconds,
            use_os_sandbox=True,
        )
        combined = f"exit_code={rc}\n{out}\n{err}".strip()
        chunks.append(wrap_untrusted_data(f"fast:{probe.name}", combined))
    return "\n\n".join(chunks)


def execute_gated_action(
    adapter: AdapterSpec,
    ledger: LedgerDB,
    token: str,
    action_name: str,
    timeout_seconds: int,
    constitution: Constitution | None = None,
) -> tuple[int, str]:
    if constitution is not None and constitution.gated_action_names:
        if action_name not in constitution.gated_action_names:
            raise UnauthorizedGateActionError(
                f"Action {action_name!r} is not listed in constitution.gated_action_names"
            )
    if action_name not in adapter.gated_actions:
        raise UnauthorizedGateActionError(f"Unknown gated action: {action_name}")
    if not ledger.consume_gate_token(token, adapter.project_id, action_name):
        raise UnauthorizedGateActionError(
            f"Invalid or already consumed gate token for {adapter.project_id}:{action_name}"
        )
    cmd = adapter.gated_actions[action_name]
    rc, out, err = run_sandboxed_cmd(
        cmd,
        cwd=adapter.workspace_path,
        writable_paths=[adapter.workspace_path],
        timeout_seconds=timeout_seconds,
        use_os_sandbox=False,
    )
    return rc, f"{out}\n{err}".strip()
