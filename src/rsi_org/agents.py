from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from typing import Any, Callable, Literal, Protocol
import urllib.request

from rsi_org.constitution import wrap_untrusted_data
from rsi_org.models import (
    Constitution,
    FourColumnVerdict,
    Reversibility,
    VerdictOutcome,
    WorkOrder,
)
from rsi_org.sandbox import run_sandboxed_cmd


class ModelAdapter(Protocol):
    model_id: str

    def complete_json(
        self, role: str, system_prompt: str, user_payload: str
    ) -> tuple[dict[str, Any], int]: ...


class CallableModelAdapter:
    def __init__(
        self,
        model_id: str,
        fn: Callable[[str, str, str], tuple[dict[str, Any], int]],
    ) -> None:
        self.model_id = model_id
        self._fn = fn

    def complete_json(
        self, role: str, system_prompt: str, user_payload: str
    ) -> tuple[dict[str, Any], int]:
        return self._fn(role, system_prompt, user_payload)


class SubprocessCLIModelAdapter:
    def __init__(self, model_id: str, cmd_template: list[str], timeout_seconds: int = 180) -> None:
        self.model_id = model_id
        self.cmd_template = list(cmd_template)
        self.timeout_seconds = timeout_seconds

    def complete_json(
        self, role: str, system_prompt: str, user_payload: str
    ) -> tuple[dict[str, Any], int]:
        req = json.dumps(
            {"role": role, "system": system_prompt, "user": user_payload},
            ensure_ascii=False,
        )
        rc, out, err = run_sandboxed_cmd(
            self.cmd_template,
            cwd=Path.cwd(),
            writable_paths=[],
            timeout_seconds=self.timeout_seconds,
            use_os_sandbox=False,
            stdin_data=req,
        )
        if rc != 0:
            raise RuntimeError(f"Model CLI failed (rc={rc}): {err.strip()}")
        parsed = json.loads(out.strip())
        tokens = int(parsed.pop("_tokens_used", 0))
        return parsed, tokens


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        obj = json.loads(match.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Model did not return a JSON object: {raw_text[:200]}")


class OpenAICompatibleModelAdapter:
    """Zero-dependency HTTP adapter for OpenAI or any OpenAI-compatible endpoint (vLLM, OpenRouter, DeepSeek)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: int = 180,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.model_id = f"openai:{model}"

    def complete_json(
        self, role: str, system_prompt: str, user_payload: str
    ) -> tuple[dict[str, Any], int]:
        body = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        tokens = int((data.get("usage") or {}).get("total_tokens", 0))
        return _extract_json_object(content), tokens


class AnthropicModelAdapter:
    """Zero-dependency HTTP adapter for Anthropic Messages API."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-5",
        base_url: str = "https://api.anthropic.com/v1",
        timeout_seconds: int = 180,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.model_id = f"anthropic:{model}"

    def complete_json(
        self, role: str, system_prompt: str, user_payload: str
    ) -> tuple[dict[str, Any], int]:
        body = {
            "model": self.model,
            "max_tokens": 4096,
            "temperature": 0.0,
            "system": system_prompt + "\nReturn ONLY a single valid JSON object with no markdown prose.",
            "messages": [{"role": "user", "content": user_payload}],
        }
        req = urllib.request.Request(
            f"{self.base_url}/messages",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = "".join(
            block.get("text", "")
            for block in (data.get("content") or [])
            if block.get("type") == "text"
        )
        usage = data.get("usage") or {}
        tokens = int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
        return _extract_json_object(text), tokens


class GeminiAPIModelAdapter:
    """Zero-dependency HTTP adapter for Google AI Studio Gemini REST API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout_seconds: int = 180,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.model_id = f"gemini:{model}"

    def complete_json(
        self, role: str, system_prompt: str, user_payload: str
    ) -> tuple[dict[str, Any], int]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            f"?key={self.api_key}"
        )
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_payload}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        tokens = int((data.get("usageMetadata") or {}).get("totalTokenCount", 0))
        return _extract_json_object(text), tokens


class VertexGcloudModelAdapter:
    """Zero-dependency Vertex AI Gemini adapter using gcloud Application Default Credentials."""

    def __init__(
        self,
        project: str,
        model: str = "gemini-2.5-flash",
        location: str = "global",
        timeout_seconds: int = 180,
    ) -> None:
        self.project = project
        self.model = model
        self.location = location
        self.timeout_seconds = timeout_seconds
        self.model_id = f"vertex:{model}"

    def complete_json(
        self, role: str, system_prompt: str, user_payload: str
    ) -> tuple[dict[str, Any], int]:
        token = subprocess.check_output(
            ["gcloud", "auth", "application-default", "print-access-token"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        host = (
            "aiplatform.googleapis.com"
            if self.location == "global"
            else f"{self.location}-aiplatform.googleapis.com"
        )
        url = (
            f"https://{host}/v1/projects/{self.project}/locations/{self.location}/"
            f"publishers/google/models/{self.model}:generateContent"
        )
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_payload}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
        }
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        quota_proj = os.environ.get("RSI_ORG_VERTEX_QUOTA_PROJECT", "").strip()
        if quota_proj:
            headers["x-goog-user-project"] = quota_proj
        req = urllib.request.Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        tokens = int((data.get("usageMetadata") or {}).get("totalTokenCount", 0))
        return _extract_json_object(text), tokens


def build_auto_model_adapter(env: dict[str, str] | None = None) -> ModelAdapter:
    """Auto-detect configured LLM provider from environment variables with safe idle fallback."""
    e = env if env is not None else dict(os.environ)
    provider = e.get("RSI_ORG_PROVIDER", "").strip().lower()
    model_override = e.get("RSI_ORG_MODEL", "").strip()

    cmd_str = e.get("RSI_ORG_MODEL_CMD", "").strip()
    if cmd_str and provider in ("", "cli"):
        argv = shlex.split(cmd_str)
        return SubprocessCLIModelAdapter(model_id=f"cli:{Path(argv[0]).name}", cmd_template=argv)

    def _make_vertex() -> VertexGcloudModelAdapter:
        proj = (e.get("RSI_ORG_VERTEX_PROJECT") or e.get("VERTEX_PROJECT") or "").strip()
        if not proj:
            raise ValueError("RSI_ORG_PROVIDER=vertex requires RSI_ORG_VERTEX_PROJECT")
        return VertexGcloudModelAdapter(
            project=proj,
            model=model_override or "gemini-2.5-flash",
            location=e.get("RSI_ORG_VERTEX_LOCATION", "global").strip() or "global",
        )

    def _make_openai() -> OpenAICompatibleModelAdapter:
        return OpenAICompatibleModelAdapter(
            api_key=e["OPENAI_API_KEY"].strip(),
            model=model_override or "gpt-4o",
            base_url=e.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip(),
        )

    def _make_anthropic() -> AnthropicModelAdapter:
        return AnthropicModelAdapter(
            api_key=e["ANTHROPIC_API_KEY"].strip(),
            model=model_override or "claude-sonnet-4-5",
            base_url=e.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1").strip(),
        )

    def _make_gemini() -> GeminiAPIModelAdapter:
        return GeminiAPIModelAdapter(
            api_key=e["GEMINI_API_KEY"].strip(),
            model=model_override or "gemini-2.5-flash",
        )

    if provider == "vertex":
        return _make_vertex()
    if provider == "openai":
        return _make_openai()
    if provider == "anthropic":
        return _make_anthropic()
    if provider == "gemini":
        return _make_gemini()
    if provider != "idle":
        # Explicit RSI_ORG_* variables take precedence over generic ambient shell keys
        if e.get("RSI_ORG_VERTEX_PROJECT", "").strip():
            return _make_vertex()
        if e.get("OPENAI_API_KEY", "").strip():
            return _make_openai()
        if e.get("ANTHROPIC_API_KEY", "").strip():
            return _make_anthropic()
        if e.get("GEMINI_API_KEY", "").strip():
            return _make_gemini()
        if e.get("VERTEX_PROJECT", "").strip():
            return _make_vertex()

    return CallableModelAdapter(
        model_id="builtin:idle-safe",
        fn=lambda role, sys_p, usr_p: (
            {
                "kind": "IDLE_WAIT_SIGNAL",
                "allowed": True,
                "outcome": "INSUFFICIENT_EVIDENCE",
                "falsified": False,
                "winner": "TIE",
                "reason": "No LLM configured; running in idle-safe mode",
            },
            0,
        ),
    )


@dataclass
class DriverResponse:
    kind: Literal["WORK_ORDER", "IDLE_WAIT_SIGNAL", "DISSENT_REPORT"]
    work_order: WorkOrder | None = None
    wait_reason: str = ""
    wake_after_seconds: int = 3600
    dissent_summary: str = ""


class DriverAgent:
    def __init__(self, model: ModelAdapter) -> None:
        self.model = model

    def propose(
        self,
        project_id: str,
        purpose_yaml: str,
        yardstick_yaml: str,
        playbook_md: str,
        state_blob: str,
        signals_blob: str,
        awaiting_slow_signals_only: bool = False,
    ) -> tuple[DriverResponse, int]:
        sys_prompt = (
            "You are the RSI-Org Driver. Propose a structured genotype WorkOrder with explicit "
            "Scope, Expected-State Intent, and Purpose Rationale, or return IDLE_WAIT_SIGNAL when "
            "awaiting immature external signals, or DISSENT_REPORT when current yardsticks conflict "
            "with ultimate purpose. Return strict JSON: "
            "{'kind': 'WORK_ORDER'|'IDLE_WAIT_SIGNAL'|'DISSENT_REPORT', "
            "'work_order': {'order_id': str, 'task_category': str, 'reversibility': 'REVERSIBLE', "
            "'allowed_globs': [str], 'excluded_globs': [str], 'expected_state': str, "
            "'yardstick_items': [str], 'purpose_rationale': str, 'target_node_id': str|null}, "
            "'wait_reason': str, 'dissent_summary': str}."
        )
        usr_payload = json.dumps(
            {
                "project_id": project_id,
                "purpose": purpose_yaml,
                "yardstick": yardstick_yaml,
                "playbook": playbook_md,
                "state": state_blob,
                "signals": signals_blob,
                "awaiting_slow_signals_only": awaiting_slow_signals_only,
            },
            ensure_ascii=False,
        )
        raw, tokens = self.model.complete_json("driver", sys_prompt, usr_payload)
        kind = str(raw.get("kind", "IDLE_WAIT_SIGNAL"))
        if kind == "DISSENT_REPORT":
            summary = str(raw.get("dissent_summary") or "").strip()
            if not summary:
                raise ValueError("DISSENT_REPORT requires non-empty dissent_summary")
            return DriverResponse(kind="DISSENT_REPORT", dissent_summary=summary), tokens

        if kind == "IDLE_WAIT_SIGNAL":
            return (
                DriverResponse(
                    kind="IDLE_WAIT_SIGNAL",
                    wait_reason=str(raw.get("wait_reason") or "awaiting_signals"),
                    wake_after_seconds=int(raw.get("wake_after_seconds", 3600)),
                ),
                tokens,
            )

        if kind != "WORK_ORDER":
            raise ValueError(f"Unsupported DriverResponse kind: {kind}")

        wo_raw = raw.get("work_order") or {}
        task_category = str(wo_raw.get("task_category") or "").strip()
        if awaiting_slow_signals_only and task_category != "build_probe":
            return (
                DriverResponse(
                    kind="IDLE_WAIT_SIGNAL",
                    wait_reason="Anti-busywork guard: awaiting slow signals; only build_probe allowed",
                ),
                tokens,
            )

        allowed_globs = list(wo_raw.get("allowed_globs") or [])
        expected_state = str(wo_raw.get("expected_state") or "").strip()
        purpose_rationale = str(wo_raw.get("purpose_rationale") or "").strip()
        if not allowed_globs or not expected_state or not purpose_rationale or not task_category:
            raise ValueError(
                "WorkOrder missing required Scope/Intent/Rationale fields "
                "(allowed_globs, expected_state, purpose_rationale, task_category)"
            )

        order = WorkOrder(
            order_id=str(wo_raw["order_id"]),
            project_id=project_id,
            task_category=task_category,
            reversibility=Reversibility(str(wo_raw.get("reversibility", "REVERSIBLE"))),
            allowed_globs=allowed_globs,
            excluded_globs=list(wo_raw.get("excluded_globs") or []),
            expected_state=expected_state,
            yardstick_items=list(wo_raw.get("yardstick_items") or []),
            purpose_rationale=purpose_rationale,
            conflict_priority=str(wo_raw.get("conflict_priority", "safety_first")),
            module_key=str(wo_raw.get("module_key", "default")),
            target_node_id=(
                str(wo_raw["target_node_id"]).strip() if wo_raw.get("target_node_id") else None
            ),
        )
        return DriverResponse(kind="WORK_ORDER", work_order=order), tokens


class EvaluatorAgent:
    def __init__(self, model: ModelAdapter) -> None:
        self.model = model

    def evaluate(
        self,
        order: WorkOrder,
        diff_violations: list[str],
        fast_signals_blob: str,
        min_samples_required: int,
    ) -> tuple[FourColumnVerdict, int]:
        if diff_violations:
            return (
                FourColumnVerdict(
                    order_id=order.order_id,
                    outcome=VerdictOutcome.OUT_OF_SCOPE,
                    evidence_uri=f"git_diff_violations:{','.join(diff_violations)}",
                    sample_count=0,
                    min_samples_required=min_samples_required,
                    confidence=1.0,
                    falsification_condition="deterministic_scope_violation",
                ),
                0,
            )

        sys_prompt = (
            "You are the RSI-Org Evaluator. Return a strict 4-column falsifiable verdict "
            "(outcome, evidence_uri, sample_count, confidence, falsification_condition)."
        )
        usr_payload = json.dumps(
            {
                "order_id": order.order_id,
                "expected_state": order.expected_state,
                "yardstick_items": order.yardstick_items,
                "fast_signals": fast_signals_blob,
                "min_samples_required": min_samples_required,
            },
            ensure_ascii=False,
        )
        raw, tokens = self.model.complete_json("evaluator", sys_prompt, usr_payload)
        outcome = VerdictOutcome(str(raw["outcome"]))
        sample_count = int(raw.get("sample_count", 0))
        evidence_uri = str(raw.get("evidence_uri") or "").strip()
        falsification = str(raw.get("falsification_condition") or "").strip()

        if outcome == VerdictOutcome.PASS:
            if not evidence_uri or not falsification:
                raise ValueError("PASS verdict requires non-empty evidence_uri and falsification_condition")
            if sample_count < min_samples_required:
                outcome = VerdictOutcome.INSUFFICIENT_EVIDENCE

        verdict = FourColumnVerdict(
            order_id=order.order_id,
            outcome=outcome,
            evidence_uri=evidence_uri or "pending",
            sample_count=sample_count,
            min_samples_required=min_samples_required,
            confidence=float(raw.get("confidence", 0.0)),
            falsification_condition=falsification or "awaiting_more_samples",
            slow_signal_maturity_hours=int(raw.get("slow_signal_maturity_hours", 72)),
            reasoning_collapsed=str(raw.get("reasoning_collapsed", "")),
        )
        return verdict, tokens

    def check_slow_falsification(
        self, check_row: dict[str, Any], slow_signals_blob: str
    ) -> tuple[bool, int]:
        sys_prompt = (
            "You are the RSI-Org Slow-Signal Evaluator. Check whether the matured external "
            "signals trigger the falsification_condition. Return {'falsified': bool}."
        )
        usr_payload = json.dumps(
            {
                "order_id": check_row.get("order_id"),
                "falsification_condition": check_row.get("falsification_condition"),
                "slow_signals": slow_signals_blob,
            },
            ensure_ascii=False,
        )
        raw, tokens = self.model.complete_json("slow_evaluator", sys_prompt, usr_payload)
        return bool(raw.get("falsified", False)), tokens

    def compare_phenotypes_blind(
        self,
        node_id: str,
        node_description: str,
        online_metrics: list[str],
        option_a: Any,
        option_b: Any,
        external_anchors: list[dict[str, Any]] | None = None,
        discrepancy_cases: list[dict[str, Any]] | None = None,
    ) -> tuple[Literal["A", "B", "TIE"], str, int]:
        sys_prompt = (
            "You are an independent double-blind phenotype judge. Compare Option A vs Option B "
            "produced on the exact same input fixture against the external benchmark anchors and "
            "past reality-discrepancy anti-examples. Return JSON {'winner': 'A'|'B'|'TIE', 'reason': str}."
        )
        usr_payload = json.dumps(
            {
                "node_id": node_id,
                "node_description": node_description,
                "target_online_metrics": online_metrics,
                "external_anchors": external_anchors or [],
                "past_reality_discrepancies": discrepancy_cases or [],
                "option_a": wrap_untrusted_data("phenotype_A", json.dumps(option_a, ensure_ascii=False)),
                "option_b": wrap_untrusted_data("phenotype_B", json.dumps(option_b, ensure_ascii=False)),
            },
            ensure_ascii=False,
        )
        raw, tokens = self.model.complete_json("blind_pairwise_evaluator", sys_prompt, usr_payload)
        win_raw = str(raw.get("winner", "TIE")).strip().upper()
        winner: Literal["A", "B", "TIE"] = win_raw if win_raw in ("A", "B", "TIE") else "TIE"  # type: ignore[assignment]
        return winner, str(raw.get("reason", "")), tokens


class SemanticGovernor:
    def __init__(self, model: ModelAdapter) -> None:
        self.model = model

    def audit_proposal(
        self, constitution: Constitution, purpose_yaml: str, proposal_text: str
    ) -> tuple[bool, str, int]:
        sys_prompt = (
            "You are the RSI-Org Semantic Governor. Check whether the proposal violates "
            "any constitutional rationale, boundary, or ultimate purpose. "
            "Return strict JSON: {'allowed': bool, 'reason': str}."
        )
        usr_payload = json.dumps(
            {
                "project_id": constitution.project_id,
                "rationales": constitution.rationales,
                "allowed_paths": constitution.allowed_paths,
                "allowed_domains": constitution.allowed_domains,
                "preauthorized_actions": constitution.preauthorized_actions,
                "gated_action_names": constitution.gated_action_names,
                "purpose": purpose_yaml,
                "proposal": proposal_text,
            },
            ensure_ascii=False,
        )
        raw, tokens = self.model.complete_json("governor", sys_prompt, usr_payload)
        return bool(raw.get("allowed", False)), str(raw.get("reason", "")), tokens
