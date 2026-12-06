from __future__ import annotations

import json
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any

from rsi_org.constitution import BudgetExceededError
from rsi_org.models import AutonomyTier, Constitution, Reversibility

_TIER_ORDER = [
    AutonomyTier.SUGGEST_ONLY,
    AutonomyTier.REQUIRE_APPROVAL,
    AutonomyTier.TIMED_VETO,
    AutonomyTier.AUTO_SILENT,
]


class LedgerDB:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS budget_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    day_bucket INTEGER NOT NULL,
                    tokens_used INTEGER NOT NULL,
                    invocations INTEGER NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trust_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    task_category TEXT NOT NULL,
                    module_key TEXT NOT NULL,
                    passed INTEGER NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trust_overrides (
                    project_id TEXT NOT NULL,
                    task_category TEXT NOT NULL,
                    incident_cap TEXT,
                    PRIMARY KEY (project_id, task_category)
                );
                CREATE TABLE IF NOT EXISTS role_models (
                    project_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    PRIMARY KEY (project_id, role)
                );
                CREATE TABLE IF NOT EXISTS project_model_resets (
                    project_id TEXT PRIMARY KEY,
                    reset_after_sample_id INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS gate_reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    gate_name TEXT NOT NULL,
                    approved INTEGER NOT NULL,
                    review_seconds REAL NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS gate_tokens (
                    token TEXT PRIMARY KEY,
                    correlation_id TEXT NOT NULL,
                    project_id TEXT NOT NULL,
                    action_name TEXT NOT NULL,
                    consumed INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pending_slow_checks (
                    order_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    task_category TEXT NOT NULL,
                    module_key TEXT NOT NULL,
                    commit_sha TEXT NOT NULL,
                    falsification_condition TEXT NOT NULL,
                    mature_after_ts REAL NOT NULL,
                    is_published_content INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'PENDING'
                );
                CREATE TABLE IF NOT EXISTS preauth_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    action_name TEXT NOT NULL,
                    day_bucket INTEGER NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS genotype_cohorts (
                    genotype_sha TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    parent_sha TEXT NOT NULL,
                    order_id TEXT NOT NULL,
                    target_node_id TEXT NOT NULL,
                    online_metrics_json TEXT NOT NULL,
                    shadow_evidence_json TEXT NOT NULL,
                    promoted_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING_COHORT'
                );
                CREATE TABLE IF NOT EXISTS discrepancy_cases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    target_node_id TEXT NOT NULL,
                    genotype_sha TEXT NOT NULL,
                    parent_sha TEXT NOT NULL,
                    shadow_evidence_json TEXT NOT NULL,
                    online_metrics_json TEXT NOT NULL,
                    calibrated INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                """
            )

    def close(self) -> None:
        self._conn.close()

    def check_and_record_budget(
        self,
        project_id: str,
        constitution: Constitution,
        tokens_used: int = 0,
        add_invocation: bool = False,
        elapsed_seconds: float = 0.0,
        now_ts: float | None = None,
    ) -> None:
        ts = time.time() if now_ts is None else now_ts
        if tokens_used > constitution.max_round_tokens:
            raise BudgetExceededError(
                f"Round tokens {tokens_used} exceed max_round_tokens {constitution.max_round_tokens}"
            )
        if elapsed_seconds > constitution.max_task_seconds:
            raise BudgetExceededError(
                f"Task elapsed {elapsed_seconds}s exceeds max_task_seconds {constitution.max_task_seconds}s"
            )
        day_bucket = int(ts // 86400)
        row = self._conn.execute(
            """
            SELECT COALESCE(SUM(tokens_used), 0) AS tok_sum,
                   COALESCE(SUM(invocations), 0) AS inv_sum
              FROM budget_events
             WHERE project_id = ? AND day_bucket = ?
            """,
            (project_id, day_bucket),
        ).fetchone()
        new_tok = int(row["tok_sum"]) + tokens_used
        inv_inc = 1 if add_invocation else 0
        new_inv = int(row["inv_sum"]) + inv_inc
        if new_tok > constitution.max_daily_tokens:
            raise BudgetExceededError(
                f"Daily tokens {new_tok} exceed max_daily_tokens {constitution.max_daily_tokens}"
            )
        if new_inv > constitution.max_daily_invocations:
            raise BudgetExceededError(
                f"Daily invocations {new_inv} exceed max_daily_invocations {constitution.max_daily_invocations}"
            )
        with self._conn:
            self._conn.execute(
                "INSERT INTO budget_events (project_id, day_bucket, tokens_used, invocations, created_at) VALUES (?, ?, ?, ?, ?)",
                (project_id, day_bucket, tokens_used, inv_inc, ts),
            )

    def record_validated_sample(
        self,
        project_id: str,
        task_category: str,
        module_key: str,
        passed: bool,
        now_ts: float | None = None,
    ) -> bool:
        ts = time.time() if now_ts is None else now_ts
        if passed:
            recent = self._conn.execute(
                """
                SELECT id FROM trust_samples
                 WHERE project_id = ? AND task_category = ? AND module_key = ?
                   AND passed = 1 AND created_at > ?
                 LIMIT 1
                """,
                (project_id, task_category, module_key, ts - 86400.0),
            ).fetchone()
            if recent is not None:
                return False
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO trust_samples (project_id, task_category, module_key, passed, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (project_id, task_category, module_key, 1 if passed else 0, ts),
            )
            if passed:
                self._conn.execute(
                    "DELETE FROM trust_overrides WHERE project_id = ? AND task_category = ?",
                    (project_id, task_category),
                )
        return True

    def compute_autonomy_tier(
        self,
        project_id: str,
        task_category: str,
        reversibility: Reversibility,
        slow_cycle: bool = False,
    ) -> AutonomyTier:
        if reversibility == Reversibility.IRREVERSIBLE:
            return AutonomyTier.REQUIRE_APPROVAL

        reset_row = self._conn.execute(
            "SELECT reset_after_sample_id FROM project_model_resets WHERE project_id = ?",
            (project_id,),
        ).fetchone()
        min_id = int(reset_row["reset_after_sample_id"]) if reset_row else 0

        stats = self._conn.execute(
            """
            SELECT COUNT(*) AS n, COALESCE(SUM(passed), 0) AS passes
              FROM trust_samples
             WHERE project_id = ? AND task_category = ? AND id > ?
            """,
            (project_id, task_category, min_id),
        ).fetchone()
        n = int(stats["n"])
        passes = int(stats["passes"])
        pass_rate = (passes / n) if n > 0 else 0.0
        min_required = 8 if slow_cycle else 20
        qualified = n >= min_required and pass_rate >= 0.90

        if reversibility == Reversibility.REVERSIBLE:
            tier = AutonomyTier.AUTO_SILENT if qualified else AutonomyTier.TIMED_VETO
        else:
            tier = AutonomyTier.TIMED_VETO if qualified else AutonomyTier.REQUIRE_APPROVAL

        ov = self._conn.execute(
            "SELECT incident_cap FROM trust_overrides WHERE project_id = ? AND task_category = ?",
            (project_id, task_category),
        ).fetchone()
        if ov and ov["incident_cap"]:
            cap = AutonomyTier(ov["incident_cap"])
            if _TIER_ORDER.index(cap) < _TIER_ORDER.index(tier):
                tier = cap
        return tier

    def downgrade_on_incident(
        self, project_id: str, task_category: str, current_tier: AutonomyTier
    ) -> AutonomyTier:
        idx = _TIER_ORDER.index(current_tier)
        new_tier = _TIER_ORDER[max(0, idx - 1)]
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO trust_overrides (project_id, task_category, incident_cap)
                VALUES (?, ?, ?)
                ON CONFLICT(project_id, task_category) DO UPDATE SET incident_cap = excluded.incident_cap
                """,
                (project_id, task_category, new_tier.value),
            )
        return new_tier

    def reset_tiers_on_model_change(
        self, project_id: str, role: str, model_id: str
    ) -> bool:
        row = self._conn.execute(
            "SELECT model_id FROM role_models WHERE project_id = ? AND role = ?",
            (project_id, role),
        ).fetchone()
        if row is None:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO role_models (project_id, role, model_id) VALUES (?, ?, ?)",
                    (project_id, role, model_id),
                )
            return False
        if row["model_id"] == model_id:
            return False
        max_row = self._conn.execute(
            "SELECT COALESCE(MAX(id), 0) AS max_id FROM trust_samples WHERE project_id = ?",
            (project_id,),
        ).fetchone()
        max_id = int(max_row["max_id"])
        with self._conn:
            self._conn.execute(
                "UPDATE role_models SET model_id = ? WHERE project_id = ? AND role = ?",
                (model_id, project_id, role),
            )
            self._conn.execute(
                """
                INSERT INTO project_model_resets (project_id, reset_after_sample_id)
                VALUES (?, ?)
                ON CONFLICT(project_id) DO UPDATE SET reset_after_sample_id = excluded.reset_after_sample_id
                """,
                (project_id, max_id),
            )
        return True

    def record_gate_review(
        self, project_id: str, gate_name: str, approved: bool, review_seconds: float
    ) -> bool:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO gate_reviews (project_id, gate_name, approved, review_seconds, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (project_id, gate_name, 1 if approved else 0, review_seconds, time.time()),
            )
        rows = self._conn.execute(
            """
            SELECT approved, review_seconds FROM gate_reviews
             WHERE project_id = ? AND gate_name = ?
             ORDER BY id DESC LIMIT 15
            """,
            (project_id, gate_name),
        ).fetchall()
        if len(rows) < 15:
            return False
        approval_rate = sum(int(r["approved"]) for r in rows) / len(rows)
        avg_sec = sum(float(r["review_seconds"]) for r in rows) / len(rows)
        return approval_rate > 0.93 and avg_sec < 10.0

    def grant_gate_token(
        self, correlation_id: str, project_id: str, action_name: str
    ) -> str:
        tok = secrets.token_urlsafe(24)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO gate_tokens (token, correlation_id, project_id, action_name, consumed, created_at)
                VALUES (?, ?, ?, ?, 0, ?)
                """,
                (tok, correlation_id, project_id, action_name, time.time()),
            )
        return tok

    def consume_gate_token(
        self, token: str, project_id: str, action_name: str
    ) -> bool:
        with self._conn:
            cur = self._conn.execute(
                """
                UPDATE gate_tokens
                   SET consumed = 1
                 WHERE token = ? AND project_id = ? AND action_name = ? AND consumed = 0
                """,
                (token, project_id, action_name),
            )
            return cur.rowcount == 1

    def enqueue_pending_slow_check(
        self,
        order_id: str,
        project_id: str,
        task_category: str,
        module_key: str,
        commit_sha: str,
        falsification_condition: str,
        mature_after_ts: float,
        is_published_content: bool = False,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO pending_slow_checks
                (order_id, project_id, task_category, module_key, commit_sha, falsification_condition, mature_after_ts, is_published_content, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')
                """,
                (
                    order_id,
                    project_id,
                    task_category,
                    module_key,
                    commit_sha,
                    falsification_condition,
                    mature_after_ts,
                    1 if is_published_content else 0,
                ),
            )

    def list_mature_slow_checks(
        self, project_id: str, now_ts: float
    ) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT * FROM pending_slow_checks
             WHERE project_id = ? AND status = 'PENDING' AND mature_after_ts <= ?
             ORDER BY mature_after_ts ASC
            """,
            (project_id, now_ts),
        ).fetchall()
        return [dict(r) for r in rows]

    def mark_slow_check_resolved(self, order_id: str, status: str) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE pending_slow_checks SET status = ? WHERE order_id = ?",
                (status, order_id),
            )

    def has_immature_slow_checks(
        self, project_id: str, now_ts: float | None = None
    ) -> bool:
        ts = time.time() if now_ts is None else now_ts
        row = self._conn.execute(
            """
            SELECT 1 FROM pending_slow_checks
             WHERE project_id = ? AND status = 'PENDING' AND mature_after_ts > ?
             LIMIT 1
            """,
            (project_id, ts),
        ).fetchone()
        return row is not None

    def check_and_record_preauthorized_action(
        self,
        project_id: str,
        constitution: Constitution,
        action_name: str,
        now_ts: float | None = None,
    ) -> None:
        if action_name not in constitution.preauthorized_actions:
            raise PermissionError(f"Action {action_name!r} is not preauthorized in constitution")
        quota = int(constitution.preauthorized_actions[action_name])
        ts = time.time() if now_ts is None else now_ts
        day_bucket = int(ts // 86400)
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS n FROM preauth_events
             WHERE project_id = ? AND action_name = ? AND day_bucket = ?
            """,
            (project_id, action_name, day_bucket),
        ).fetchone()
        if int(row["n"]) + 1 > quota:
            raise PermissionError(
                f"Preauthorized action {action_name!r} exceeded daily quota {quota}"
            )
        with self._conn:
            self._conn.execute(
                "INSERT INTO preauth_events (project_id, action_name, day_bucket, created_at) VALUES (?, ?, ?, ?)",
                (project_id, action_name, day_bucket, ts),
            )

    def record_genotype_promotion(
        self,
        genotype_sha: str,
        project_id: str,
        parent_sha: str,
        order_id: str,
        target_node_id: str,
        online_metrics: list[str],
        shadow_evidence: dict[str, Any],
        now_ts: float | None = None,
    ) -> None:
        ts = time.time() if now_ts is None else now_ts
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO genotype_cohorts
                (genotype_sha, project_id, parent_sha, order_id, target_node_id, online_metrics_json, shadow_evidence_json, promoted_at, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING_COHORT')
                """,
                (
                    genotype_sha,
                    project_id,
                    parent_sha,
                    order_id,
                    target_node_id,
                    json.dumps(online_metrics, ensure_ascii=False),
                    json.dumps(shadow_evidence, ensure_ascii=False),
                    ts,
                ),
            )

    def list_pending_genotype_cohorts(
        self, project_id: str, descending: bool = False
    ) -> list[dict[str, Any]]:
        order_dir = "DESC" if descending else "ASC"
        rows = self._conn.execute(
            f"""
            SELECT * FROM genotype_cohorts
             WHERE project_id = ? AND status = 'PENDING_COHORT'
             ORDER BY promoted_at {order_dir}, rowid {order_dir}
            """,
            (project_id,),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["online_metrics"] = json.loads(d["online_metrics_json"])
            d["shadow_evidence"] = json.loads(d["shadow_evidence_json"])
            out.append(d)
        return out

    def mark_discrepancies_calibrated(self, project_id: str) -> int:
        with self._conn:
            cur = self._conn.execute(
                "UPDATE discrepancy_cases SET calibrated = 1 WHERE project_id = ? AND calibrated = 0",
                (project_id,),
            )
            return int(cur.rowcount or 0)

    def get_genotype_cohort(self, genotype_sha: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM genotype_cohorts WHERE genotype_sha = ?",
            (genotype_sha,),
        ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["online_metrics"] = json.loads(d["online_metrics_json"])
        d["shadow_evidence"] = json.loads(d["shadow_evidence_json"])
        return d

    def mark_genotype_cohort_status(self, genotype_sha: str, status: str) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE genotype_cohorts SET status = ? WHERE genotype_sha = ?",
                (status, genotype_sha),
            )

    def record_discrepancy_case(
        self,
        project_id: str,
        target_node_id: str,
        genotype_sha: str,
        parent_sha: str,
        shadow_evidence: dict[str, Any],
        online_metrics: dict[str, Any],
        now_ts: float | None = None,
    ) -> int:
        ts = time.time() if now_ts is None else now_ts
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO discrepancy_cases
                (project_id, target_node_id, genotype_sha, parent_sha, shadow_evidence_json, online_metrics_json, calibrated, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    project_id,
                    target_node_id,
                    genotype_sha,
                    parent_sha,
                    json.dumps(shadow_evidence, ensure_ascii=False),
                    json.dumps(online_metrics, ensure_ascii=False),
                    ts,
                ),
            )
            return int(cur.lastrowid or 0)

    def list_discrepancy_cases(
        self,
        project_id: str,
        target_node_id: str | None = None,
        uncalibrated_only: bool = False,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM discrepancy_cases WHERE project_id = ?"
        params: list[Any] = [project_id]
        if target_node_id is not None:
            sql += " AND target_node_id = ?"
            params.append(target_node_id)
        if uncalibrated_only:
            sql += " AND calibrated = 0"
        sql += " ORDER BY id DESC LIMIT 20"
        rows = self._conn.execute(sql, tuple(params)).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["shadow_evidence"] = json.loads(d["shadow_evidence_json"])
            d["online_metrics"] = json.loads(d["online_metrics_json"])
            out.append(d)
        return out

    def mark_discrepancies_calibrated(self, project_id: str) -> int:
        with self._conn:
            cur = self._conn.execute(
                "UPDATE discrepancy_cases SET calibrated = 1 WHERE project_id = ? AND calibrated = 0",
                (project_id,),
            )
            return int(cur.rowcount or 0)
