from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Protocol
import urllib.request
import yaml

from rsi_org.models import AdvisoryEnvelope, AdvisorReply, EnvelopeKind


@dataclass(frozen=True)
class ChannelCapabilities:
    supports_buttons: bool
    supports_threads: bool
    supports_images: bool


class ChannelProvider(Protocol):
    name: str

    def capabilities(self) -> ChannelCapabilities: ...

    def send(self, envelope: AdvisoryEnvelope) -> str: ...

    def poll_replies(self) -> list[AdvisorReply]: ...


def format_envelope_text(envelope: AdvisoryEnvelope) -> str:
    lines = [f"[{envelope.project_id} | {envelope.kind.value}] {envelope.headline}"]
    for b in envelope.bullets:
        lines.append(f"- {b}")
    if envelope.decision_options:
        lines.append("待你拍板:")
        for idx, opt in enumerate(envelope.decision_options, 1):
            default_tag = " (默认)" if envelope.default_option == opt else ""
            lines.append(f"  {idx}. {opt}{default_tag}")
        lines.append(f"回复指令: rsi-org reply {envelope.correlation_id} <编号>  [{envelope.correlation_id}]")
    else:
        lines.append(f"[{envelope.correlation_id}]")
    return "\n".join(lines)


class CLIInboxChannel:
    name = "cli_inbox"

    def __init__(self, inbox_dir: Path) -> None:
        self.inbox_dir = Path(inbox_dir)
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self._pending_file = self.inbox_dir / "pending.jsonl"
        self._history_file = self.inbox_dir / "history.jsonl"
        self._deferred_file = self.inbox_dir / "deferred_digests.jsonl"
        self._replies_file = self.inbox_dir / "replies.jsonl"
        self._timestamps_file = self.inbox_dir / "sent_timestamps.json"

    def capabilities(self) -> ChannelCapabilities:
        return ChannelCapabilities(supports_buttons=False, supports_threads=False, supports_images=False)

    def _load_timestamps(self) -> dict[str, float]:
        if self._timestamps_file.exists():
            return json.loads(self._timestamps_file.read_text(encoding="utf-8"))
        return {}

    def _save_timestamps(self, data: dict[str, float]) -> None:
        self._timestamps_file.write_text(json.dumps(data), encoding="utf-8")

    def send(self, envelope: AdvisoryEnvelope) -> str:
        rec = asdict(envelope)
        rec["kind"] = envelope.kind.value
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with self._pending_file.open("a", encoding="utf-8") as fh:
            fh.write(line)
        with self._history_file.open("a", encoding="utf-8") as fh:
            fh.write(line)
        ts_map = self._load_timestamps()
        ts_map.setdefault(envelope.correlation_id, time.time())
        self._save_timestamps(ts_map)
        return envelope.correlation_id

    def get_envelope_by_id(self, correlation_id: str) -> AdvisoryEnvelope | None:
        if not self._history_file.exists():
            return None
        found: AdvisoryEnvelope | None = None
        for line in self._history_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("correlation_id") == correlation_id:
                d["kind"] = EnvelopeKind(d["kind"])
                found = AdvisoryEnvelope(**d)
        return found

    def get_elapsed_seconds(self, correlation_id: str, default: float = 15.0) -> float:
        ts_map = self._load_timestamps()
        if correlation_id not in ts_map:
            return default
        return max(time.time() - float(ts_map[correlation_id]), 0.1)

    def queue_deferred_digest(self, envelope: AdvisoryEnvelope) -> None:
        rec = asdict(envelope)
        rec["kind"] = envelope.kind.value
        with self._deferred_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def list_pending(self) -> list[AdvisoryEnvelope]:
        if not self._pending_file.exists():
            return []
        items: list[AdvisoryEnvelope] = []
        for line in self._pending_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            d["kind"] = EnvelopeKind(d["kind"])
            items.append(AdvisoryEnvelope(**d))
        return items

    def submit_cli_reply(
        self,
        correlation_id: str,
        selected_option: str,
        comment: str = "",
        review_seconds: float | None = None,
    ) -> AdvisorReply:
        now = time.time()
        pending = self.list_pending()
        resolved_opt = selected_option
        remaining: list[AdvisoryEnvelope] = []
        for env in pending:
            if env.correlation_id == correlation_id:
                if selected_option.isdigit():
                    idx = int(selected_option) - 1
                    if 0 <= idx < len(env.decision_options):
                        resolved_opt = env.decision_options[idx]
            else:
                remaining.append(env)

        if remaining:
            with self._pending_file.open("w", encoding="utf-8") as fh:
                for env in remaining:
                    rec = asdict(env)
                    rec["kind"] = env.kind.value
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        elif self._pending_file.exists():
            self._pending_file.unlink()

        ts_map = self._load_timestamps()
        sent_at = ts_map.get(correlation_id, now - 15.0)
        computed_sec = max(now - sent_at, 0.1) if review_seconds is None else review_seconds
        reply = AdvisorReply(
            correlation_id=correlation_id,
            selected_option=resolved_opt,
            comment=comment,
            review_seconds=computed_sec,
            replied_at=now,
        )
        with self._replies_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(reply), ensure_ascii=False) + "\n")
        return reply

    def poll_replies(self) -> list[AdvisorReply]:
        if not self._replies_file.exists():
            return []
        out = [
            AdvisorReply(**json.loads(line))
            for line in self._replies_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self._replies_file.unlink()
        return out


def _default_http_transport(url: str, payload: dict[str, Any]) -> int:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return int(resp.status)


class WebhookChatChannel:
    def __init__(
        self,
        name: str,
        webhook_url: str,
        transport: Callable[[str, dict[str, Any]], int] | None = None,
    ) -> None:
        self.name = name
        self.webhook_url = webhook_url
        self._transport = transport or _default_http_transport

    def capabilities(self) -> ChannelCapabilities:
        return ChannelCapabilities(supports_buttons=False, supports_threads=False, supports_images=False)

    def _build_payload(self, text: str) -> dict[str, Any]:
        low = self.webhook_url.lower()
        if "open.feishu.cn" in low or "open.larksuite.com" in low:
            return {"msg_type": "text", "content": {"text": text}}
        if "qyapi.weixin.qq.com" in low:
            return {"msgtype": "text", "text": {"content": text}}
        return {"text": text}

    def send(self, envelope: AdvisoryEnvelope) -> str:
        text = format_envelope_text(envelope)
        payload = self._build_payload(text)
        self._transport(self.webhook_url, payload)
        return envelope.correlation_id

    def poll_replies(self) -> list[AdvisorReply]:
        return []


class NotificationHub:
    def __init__(
        self,
        providers: list[ChannelProvider],
        fallback: CLIInboxChannel,
        interruption_threshold: float = 0.35,
    ) -> None:
        self.providers = list(providers)
        self.fallback = fallback
        self.interruption_threshold = interruption_threshold

    def should_interrupt(
        self, uncertainty: float, error_cost: float, irreversibility_weight: float
    ) -> bool:
        return (uncertainty * error_cost * irreversibility_weight) > self.interruption_threshold

    def dispatch(
        self,
        envelope: AdvisoryEnvelope,
        uncertainty: float = 1.0,
        error_cost: float = 1.0,
        irreversibility_weight: float = 1.0,
    ) -> str:
        always_push = envelope.kind in (EnvelopeKind.GATE_APPROVAL, EnvelopeKind.INCIDENT_REPAIR)
        if not always_push and envelope.kind != EnvelopeKind.DIGEST:
            if not self.should_interrupt(uncertainty, error_cost, irreversibility_weight):
                self.fallback.queue_deferred_digest(envelope)
                return "DEFERRED_DIGEST"

        # Always register in local CLI inbox so correlation_id can be answered via CLI even for one-way webhooks
        self.fallback.send(envelope)

        if not self.providers:
            return f"SENT:{self.fallback.name}"

        for provider in self.providers:
            try:
                provider.send(envelope)
                return f"SENT:{provider.name}"
            except Exception:
                continue
        return f"FALLBACK:{self.fallback.name}"

    def collect_replies(self) -> list[AdvisorReply]:
        replies: list[AdvisorReply] = []
        for provider in self.providers:
            try:
                replies.extend(provider.poll_replies())
            except Exception:
                continue
        replies.extend(self.fallback.poll_replies())
        return replies


def load_hub_from_config(config_path: Path | None, inbox_dir: Path) -> NotificationHub:
    inbox = CLIInboxChannel(inbox_dir)
    if config_path is None or not config_path.exists():
        return NotificationHub(providers=[], fallback=inbox)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    threshold = float(cfg.get("interruption_threshold", 0.35))
    providers: list[ChannelProvider] = []
    for entry in cfg.get("channels") or []:
        url = str(entry.get("webhook_url") or "").strip()
        name = str(entry.get("name") or "webhook").strip()
        if url:
            providers.append(WebhookChatChannel(name=name, webhook_url=url))
    return NotificationHub(providers=providers, fallback=inbox, interruption_threshold=threshold)
