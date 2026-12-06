from __future__ import annotations

from pathlib import Path
from typing import Any

from rsi_org.channels import (
    CLIInboxChannel,
    ChannelCapabilities,
    NotificationHub,
    WebhookChatChannel,
    load_hub_from_config,
)
from rsi_org.models import AdvisoryEnvelope, EnvelopeKind


def test_interruption_gate_suppresses_low_risk_and_routes_to_digest_queue(tmp_path: Path) -> None:
    sent_payloads: list[tuple[str, dict[str, Any]]] = []

    def fake_transport(url: str, payload: dict[str, Any]) -> int:
        sent_payloads.append((url, payload))
        return 200

    inbox = CLIInboxChannel(tmp_path / "inbox")
    gchat = WebhookChatChannel("google_chat", "https://chat.googleapis.com/v1/spaces/AAA/messages", transport=fake_transport)
    hub = NotificationHub(providers=[gchat], fallback=inbox, interruption_threshold=0.35)

    # Low risk PURPOSE_COEVOLVE (0.2 * 0.3 * 0.2 = 0.012 < 0.35) -> suppressed from live push, queued locally
    low_env = AdvisoryEnvelope(
        correlation_id="REQ-LOW",
        project_id="alpha-pipeline",
        kind=EnvelopeKind.PURPOSE_COEVOLVE,
        headline="微调标尺说明文案",
        bullets=["不改变任何阈值"],
        decision_options=["批准", "跳过"],
        default_option="批准",
    )
    status = hub.dispatch(low_env, uncertainty=0.2, error_cost=0.3, irreversibility_weight=0.2)
    assert status == "DEFERRED_DIGEST"
    assert len(sent_payloads) == 0

    # GATE_APPROVAL and INCIDENT_REPAIR always interrupt regardless of low product
    gate_env = AdvisoryEnvelope(
        correlation_id="REQ-GATE",
        project_id="beta-agent",
        kind=EnvelopeKind.GATE_APPROVAL,
        headline="请求上传 TestFlight Build 108",
        bullets=["字面: ./ops/release-testflight.sh", "最坏后果: 外部测试员收到新包"],
        decision_options=["批准", "驳回"],
    )
    gate_status = hub.dispatch(gate_env, uncertainty=0.1, error_cost=0.1, irreversibility_weight=0.1)
    assert gate_status == "SENT:google_chat"
    assert len(sent_payloads) == 1


def test_webhook_formats_google_chat_and_feishu_with_numbered_reply_instructions() -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    def fake_transport(url: str, payload: dict[str, Any]) -> int:
        captured.append((url, payload))
        return 200

    env = AdvisoryEnvelope(
        correlation_id="REQ-01",
        project_id="alpha-pipeline",
        kind=EnvelopeKind.PURPOSE_COEVOLVE,
        headline="标尺反转 10 秒抽检",
        bullets=["样本 EP230: 旧标尺判不合格，新标尺判合格"],
        decision_options=["算正例", "算反例"],
        default_option="算反例",
    )

    gchat = WebhookChatChannel("google_chat", "https://chat.googleapis.com/v1/spaces/X/messages", transport=fake_transport)
    feishu = WebhookChatChannel("feishu_lark", "https://open.feishu.cn/open-apis/bot/v2/hook/abc", transport=fake_transport)
    assert gchat.capabilities() == ChannelCapabilities(supports_buttons=False, supports_threads=False, supports_images=False)

    gchat.send(env)
    feishu.send(env)

    assert "text" in captured[0][1]
    assert "[REQ-01]" in captured[0][1]["text"]
    assert "1. 算正例" in captured[0][1]["text"]
    assert "2. 算反例" in captured[0][1]["text"]

    assert captured[1][1]["msg_type"] == "text"
    assert "[REQ-01]" in captured[1][1]["content"]["text"]


def test_hub_falls_back_to_cli_inbox_when_primary_provider_raises(tmp_path: Path) -> None:
    def broken_transport(url: str, payload: dict[str, Any]) -> int:
        raise OSError("network down")

    inbox = CLIInboxChannel(tmp_path / "inbox")
    broken = WebhookChatChannel("slack", "https://hooks.slack.com/services/T/B/X", transport=broken_transport)
    hub = NotificationHub(providers=[broken], fallback=inbox)

    env = AdvisoryEnvelope(
        correlation_id="REQ-99",
        project_id="alpha-pipeline",
        kind=EnvelopeKind.INCIDENT_REPAIR,
        headline="越界修改已自动回滚",
        bullets=["影响: ops/deploy.sh", "自主等级已下调至 TIMED_VETO"],
        decision_options=["知悉", "暂停项目"],
    )
    res = hub.dispatch(env)
    assert res == "FALLBACK:cli_inbox"
    pending = inbox.list_pending()
    assert len(pending) == 1
    assert pending[0].correlation_id == "REQ-99"

    inbox.submit_cli_reply("REQ-99", selected_option="1")
    replies = hub.collect_replies()
    assert len(replies) == 1
    assert replies[0].correlation_id == "REQ-99"
    assert replies[0].selected_option == "知悉"
    assert replies[0].review_seconds > 0
    assert inbox.list_pending() == []


def test_load_hub_from_config_reads_configured_channels(tmp_path: Path) -> None:
    cfg = tmp_path / "channels.yaml"
    cfg.write_text(
        "interruption_threshold: 0.4\n"
        "channels:\n"
        "  - name: google_chat\n"
        "    webhook_url: https://chat.googleapis.com/v1/spaces/S/messages\n",
        encoding="utf-8",
    )
    hub = load_hub_from_config(cfg, tmp_path / "inbox")
    assert hub.interruption_threshold == 0.4
    assert len(hub.providers) == 1
    assert hub.providers[0].name == "google_chat"
