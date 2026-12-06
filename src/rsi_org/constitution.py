from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import yaml

from rsi_org.models import Constitution


class ConstitutionalTamperError(PermissionError):
    """Raised when constitution.yaml fails SHA-256 integrity verification."""


class BudgetExceededError(RuntimeError):
    """Raised when C2 token, invocation, or duration limits are exceeded."""


_UNTRUSTED_TAG_RE = re.compile(r"<\s*/?\s*untrusted_data\b[^>]*>?", re.IGNORECASE)


def load_and_verify_constitution(
    yaml_path: Path, expected_sha256: str | None = None
) -> tuple[Constitution, str]:
    raw_bytes = yaml_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ConstitutionalTamperError(
            f"Constitution SHA-256 mismatch for {yaml_path}: expected {expected_sha256}, got {actual_sha256}"
        )
    data = yaml.safe_load(raw_bytes.decode("utf-8")) or {}
    const = Constitution(
        project_id=str(data["project_id"]),
        max_daily_tokens=int(data["max_daily_tokens"]),
        max_round_tokens=int(data["max_round_tokens"]),
        max_daily_invocations=int(data["max_daily_invocations"]),
        max_task_seconds=int(data["max_task_seconds"]),
        allowed_paths=list(data.get("allowed_paths") or []),
        allowed_domains=list(data.get("allowed_domains") or []),
        preauthorized_actions={str(k): int(v) for k, v in (data.get("preauthorized_actions") or {}).items()},
        gated_action_names=list(data.get("gated_action_names") or []),
        rationales={str(k): str(v) for k, v in (data.get("rationales") or {}).items()},
    )
    return const, actual_sha256


def verify_workspace_allowed(constitution: Constitution, workspace_path: Path) -> None:
    if not constitution.allowed_paths:
        return
    ws = Path(workspace_path).resolve()
    for raw_allowed in constitution.allowed_paths:
        allowed = Path(os.path.expanduser(raw_allowed)).resolve()
        if ws == allowed or ws.is_relative_to(allowed):
            return
    raise PermissionError(
        f"Workspace {ws} is outside constitution.allowed_paths: {constitution.allowed_paths}"
    )


def _escape_tag_match(match: re.Match[str]) -> str:
    return match.group(0).replace("<", "&lt;").replace(">", "&gt;")


def wrap_untrusted_data(source: str, raw_text: str) -> str:
    safe_source = re.sub(r"[^a-zA-Z0-9_.:/-]", "_", source)
    sanitized = _UNTRUSTED_TAG_RE.sub(_escape_tag_match, raw_text or "")
    return f'<untrusted_data source="{safe_source}">\n{sanitized}\n</untrusted_data>'
