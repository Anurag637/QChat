import csv
import io
import json
import math
from typing import Dict, List, Optional

from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.budget import get_daily_spend
from backend.app.core.config import get_settings
from backend.app.db.models import InferenceLog
from backend.app.models.registry import model_registry
from backend.app.resilience.circuit_breaker import CircuitBreakerRegistry, CircuitState
from backend.app.schemas.metrics import (
    CircuitStatusSchema,
    MetricsResponse,
    PerModelMetrics,
    RecentRequestLog,
)


class MonitoringService:
    """Computes SQL-aggregated metrics, throughput, daily spend, Prometheus output, and log exports."""

    def __init__(self, db: AsyncSession, circuits: Optional[CircuitBreakerRegistry] = None, user_id: Optional[str] = None):
        self.db = db
        self.circuits = circuits or CircuitBreakerRegistry()
        self.user_id = user_id

    def _owner_filter(self):
        return InferenceLog.user_id == self.user_id if self.user_id else InferenceLog.user_id.is_(None)

    async def get_system_metrics(self) -> MetricsResponse:
        settings = get_settings()
        daily_spend = await get_daily_spend(self.db, user_id=self.user_id)
        owner_cond = self._owner_filter()
        circuit_states = {
            m.id: CircuitStatusSchema(
                model_id=m.id,
                state=self.circuits.get(m.id).snapshot().state,
                failure_count=self.circuits.get(m.id).snapshot().failure_count,
            )
            for m in model_registry.list_models()
            if m.is_visible_to(self.user_id)
        }

        summary_stmt = select(
            func.count(InferenceLog.id).label("total"),
            func.coalesce(func.sum(case((InferenceLog.status == "success", 1), else_=0)), 0).label("success_count"),
            func.coalesce(func.sum(case((InferenceLog.cache_hit.is_(True), 1), else_=0)), 0).label("cache_hits"),
            func.coalesce(func.sum(case((InferenceLog.cache_type == "semantic", 1), else_=0)), 0).label(
                "semantic_hits"
            ),
            func.coalesce(
                func.sum(case((InferenceLog.fallback_triggered.is_(True), 1), else_=0)), 0
            ).label("fallbacks"),
            func.coalesce(func.avg(InferenceLog.latency_ms), 0.0).label("avg_latency"),
            func.coalesce(func.avg(InferenceLog.tokens_per_second), 0.0).label("avg_tps"),
            func.coalesce(
                func.sum(InferenceLog.cost_estimate + func.coalesce(InferenceLog.shadow_cost, 0.0)), 0.0
            ).label("total_cost"),
            func.coalesce(func.sum(case((InferenceLog.feedback == "up", 1), else_=0)), 0).label("fb_up"),
            func.coalesce(func.sum(case((InferenceLog.feedback == "down", 1), else_=0)), 0).label("fb_down"),
        ).where(owner_cond)
        summary_row = (await self.db.execute(summary_stmt)).one()

        total = int(summary_row.total or 0)
        if total == 0:
            return MetricsResponse(
                total_requests=0,
                success_rate=0.0,
                error_rate=0.0,
                avg_latency_ms=0.0,
                p50_latency_ms=0.0,
                p95_latency_ms=0.0,
                avg_tokens_per_sec=0.0,
                cache_hit_rate=0.0,
                semantic_cache_hits=0,
                fallback_rate=0.0,
                total_cost=0.0,
                daily_spend_usd=daily_spend,
                daily_budget_usd=settings.MAX_DAILY_BUDGET_USD,
                feedback_count=0,
                feedback_positive_rate=None,
                circuit_states=circuit_states,
                per_model_stats={},
                recent_requests=[],
            )

        success_count = int(summary_row.success_count or 0)
        error_count = total - success_count
        cache_hits = int(summary_row.cache_hits or 0)
        semantic_hits = int(summary_row.semantic_hits or 0)
        fallbacks = int(summary_row.fallbacks or 0)
        fb_up = int(summary_row.fb_up or 0)
        fb_down = int(summary_row.fb_down or 0)
        fb_total = fb_up + fb_down
        fb_rate = round(fb_up / fb_total, 4) if fb_total > 0 else None

        latencies_stmt = (
            select(InferenceLog.latency_ms).where(owner_cond).order_by(InferenceLog.id.desc()).limit(500)
        )
        latencies = sorted(float(v or 0.0) for v in (await self.db.execute(latencies_stmt)).scalars().all())
        p50 = self._percentile(latencies, 50)
        p95 = self._percentile(latencies, 95)

        per_model_stmt = (
            select(
                InferenceLog.selected_model.label("model"),
                func.count(InferenceLog.id).label("requests"),
                func.coalesce(func.sum(case((InferenceLog.status != "success", 1), else_=0)), 0).label("errors"),
                func.coalesce(func.avg(InferenceLog.latency_ms), 0.0).label("avg_latency"),
                func.coalesce(func.avg(InferenceLog.tokens_per_second), 0.0).label("avg_tps"),
                func.coalesce(func.sum(InferenceLog.cost_estimate), 0.0).label("total_cost"),
            )
            .where(owner_cond)
            .group_by(InferenceLog.selected_model)
            .order_by(func.count(InferenceLog.id).desc())
        )
        per_model_rows = (await self.db.execute(per_model_stmt)).all()
        per_model_stats = {
            row.model: PerModelMetrics(
                requests=int(row.requests),
                error_rate=round(int(row.errors) / int(row.requests), 4) if row.requests else 0.0,
                avg_latency_ms=round(float(row.avg_latency or 0.0), 2),
                avg_tokens_per_sec=round(float(row.avg_tps or 0.0), 2),
                total_cost=round(float(row.total_cost or 0.0), 6),
            )
            for row in per_model_rows
        }

        recent_stmt = select(InferenceLog).where(owner_cond).order_by(InferenceLog.id.desc()).limit(15)
        recent_rows = (await self.db.execute(recent_stmt)).scalars().all()
        recent_requests = [
            RecentRequestLog(
                request_id=row.request_id,
                timestamp=row.timestamp.isoformat() if row.timestamp else None,
                selected_model=row.selected_model,
                routing_policy=row.routing_policy or "balanced",
                intent=row.intent,
                complexity=row.complexity,
                latency_ms=round(float(row.latency_ms or 0.0), 2),
                tokens_per_second=round(float(row.tokens_per_second or 0.0), 2),
                cost_estimate=round(float(row.cost_estimate or 0.0), 6),
                cache_hit=bool(row.cache_hit),
                cache_type=row.cache_type or "miss",
                guardrail_flags=row.guardrail_flags or "",
                fallback_triggered=bool(row.fallback_triggered),
                status=row.status,
                feedback=row.feedback,
            )
            for row in recent_rows
        ]

        return MetricsResponse(
            total_requests=total,
            success_rate=round(success_count / total, 4),
            error_rate=round(error_count / total, 4),
            avg_latency_ms=round(float(summary_row.avg_latency or 0.0), 2),
            p50_latency_ms=round(p50, 2),
            p95_latency_ms=round(p95, 2),
            avg_tokens_per_sec=round(float(summary_row.avg_tps or 0.0), 2),
            cache_hit_rate=round(cache_hits / total, 4),
            semantic_cache_hits=semantic_hits,
            fallback_rate=round(fallbacks / total, 4),
            total_cost=round(float(summary_row.total_cost or 0.0), 6),
            daily_spend_usd=daily_spend,
            daily_budget_usd=settings.MAX_DAILY_BUDGET_USD,
            feedback_count=fb_total,
            feedback_positive_rate=fb_rate,
            circuit_states=circuit_states,
            per_model_stats=per_model_stats,
            recent_requests=recent_requests,
        )

    @staticmethod
    async def get_telemetry_hints(db: AsyncSession, user_id: Optional[str] = None) -> Dict[str, Dict[str, float]]:
        """Aggregate empirical avg latency and net user feedback score per model for SmartRouter."""
        owner_cond = InferenceLog.user_id == user_id if user_id else InferenceLog.user_id.is_(None)
        stmt = (
            select(
                InferenceLog.selected_model.label("model"),
                func.avg(InferenceLog.latency_ms).label("avg_latency"),
                func.coalesce(func.sum(case((InferenceLog.feedback == "up", 1), else_=0)), 0).label("up_cnt"),
                func.coalesce(func.sum(case((InferenceLog.feedback == "down", 1), else_=0)), 0).label("down_cnt"),
            )
            .where(InferenceLog.status == "success", owner_cond)
            .group_by(InferenceLog.selected_model)
        )
        rows = (await db.execute(stmt)).all()
        hints: Dict[str, Dict[str, float]] = {}
        for row in rows:
            up_cnt = int(row.up_cnt or 0)
            down_cnt = int(row.down_cnt or 0)
            fb_total = up_cnt + down_cnt
            fb_bonus = ((up_cnt - down_cnt) / fb_total) * 0.08 if fb_total > 0 else 0.0
            hints[row.model] = {
                "avg_latency_ms": float(row.avg_latency or 0.0),
                "feedback_bonus": round(fb_bonus, 4),
            }
        return hints

    async def prometheus_metrics(self) -> str:
        """Render metrics in standard Prometheus text exposition format."""
        m = await self.get_system_metrics()
        lines = [
            "# HELP qchat_requests_total Total inference requests processed",
            "# TYPE qchat_requests_total counter",
            f"qchat_requests_total {m.total_requests}",
            "# HELP qchat_latency_ms_avg Average inference latency in milliseconds",
            "# TYPE qchat_latency_ms_avg gauge",
            f"qchat_latency_ms_avg {m.avg_latency_ms}",
            "# HELP qchat_latency_ms_p95 95th percentile latency in milliseconds",
            "# TYPE qchat_latency_ms_p95 gauge",
            f"qchat_latency_ms_p95 {m.p95_latency_ms}",
            "# HELP qchat_cost_usd_total Cumulative estimated spend in USD",
            "# TYPE qchat_cost_usd_total counter",
            f"qchat_cost_usd_total {m.total_cost}",
            "# HELP qchat_semantic_cache_hits_total Total semantic cache hits",
            "# TYPE qchat_semantic_cache_hits_total counter",
            f"qchat_semantic_cache_hits_total {m.semantic_cache_hits}",
            "# HELP qchat_circuit_open Whether circuit breaker is open (1) or not (0)",
            "# TYPE qchat_circuit_open gauge",
        ]
        for model_id, cs in m.circuit_states.items():
            safe_id = model_id.replace('"', '\\"')
            val = 1 if cs.state == CircuitState.OPEN.value else 0
            lines.append(f'qchat_circuit_open{{model="{safe_id}"}} {val}')
        return "\n".join(lines) + "\n"

    async def export_logs(self, fmt: str = "json", limit: int = 500) -> str:
        stmt = select(InferenceLog).where(self._owner_filter()).order_by(InferenceLog.id.desc()).limit(limit)
        rows = (await self.db.execute(stmt)).scalars().all()

        records = [
            {
                "request_id": r.request_id,
                "timestamp": r.timestamp.isoformat() if r.timestamp else "",
                "selected_model": r.selected_model,
                "routing_policy": r.routing_policy,
                "strategy_used": r.strategy_used,
                "intent": r.intent,
                "complexity": r.complexity,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "latency_ms": round(float(r.latency_ms or 0.0), 2),
                "tokens_per_second": round(float(r.tokens_per_second or 0.0), 2),
                "cost_estimate": round(float(r.cost_estimate or 0.0), 6),
                "cache_hit": bool(r.cache_hit),
                "cache_type": r.cache_type,
                "guardrail_flags": r.guardrail_flags,
                "fallback_triggered": bool(r.fallback_triggered),
                "status": r.status,
            }
            for r in rows
        ]

        if fmt.lower() == "csv":
            buf = io.StringIO()
            fieldnames = list(records[0].keys()) if records else [
                "request_id",
                "timestamp",
                "selected_model",
                "routing_policy",
                "strategy_used",
                "intent",
                "complexity",
                "prompt_tokens",
                "completion_tokens",
                "latency_ms",
                "tokens_per_second",
                "cost_estimate",
                "cache_hit",
                "cache_type",
                "guardrail_flags",
                "fallback_triggered",
                "status",
            ]
            writer = csv.DictWriter(buf, fieldnames=fieldnames)
            writer.writeheader()
            for row in records:
                writer.writerow({k: self._csv_safe(v) for k, v in row.items()})
            return buf.getvalue()

        return json.dumps(records, indent=2)

    @staticmethod
    def _percentile(sorted_values: List[float], pct: int) -> float:
        if not sorted_values:
            return 0.0
        idx = max(0, min(len(sorted_values) - 1, math.ceil((pct / 100.0) * len(sorted_values)) - 1))
        return sorted_values[idx]

    @staticmethod
    def _csv_safe(value):
        if isinstance(value, str) and value[:1] in ("=", "+", "-", "@"):
            return f"'{value}"
        return value
