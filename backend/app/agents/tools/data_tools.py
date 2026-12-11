import csv
import io
import statistics
from typing import Any, Dict, List

from sqlalchemy import select

from backend.app.agents.tools.base import AgentContext, AgentTool, ToolExecutionResult
from backend.app.db.models import UserDocument


_ID_LIKE_COLS = {"id", "row", "index", "year", "code", "zip", "postal_code"}


def _parse_numeric_value(raw: str) -> float:
    cleaned = (raw or "").strip().replace(",", "").lstrip("$€£¥₹").rstrip("%").strip()
    if not cleaned:
        raise ValueError("Empty value")
    return float(cleaned)


def summarize_csv_content(filename: str, csv_text: str) -> Dict[str, Any]:
    """Parse CSV text cleanly and return column stats + chartable numeric series without code exec."""
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    if not reader.fieldnames:
        raise ValueError("CSV contains no header row.")

    fields = [str(f).strip() for f in reader.fieldnames if f is not None][:25]
    rows: List[Dict[str, str]] = []
    for idx, row in enumerate(reader):
        if idx >= 5000:
            break
        rows.append(row)

    numeric_stats: Dict[str, Dict[str, float]] = {}
    categorical_top: Dict[str, Dict[str, int]] = {}

    for col in fields:
        nums: List[float] = []
        counts: Dict[str, int] = {}
        for r in rows:
            val = (r.get(col) or "").strip()
            if not val:
                continue
            counts[val] = counts.get(val, 0) + 1
            try:
                nums.append(_parse_numeric_value(val))
            except ValueError:
                pass
        if nums and len(nums) >= max(1, len(rows) // 3):
            numeric_stats[col] = {
                "count": len(nums),
                "min": round(min(nums), 4),
                "max": round(max(nums), 4),
                "mean": round(statistics.mean(nums), 4),
                "median": round(statistics.median(nums), 4),
            }
        else:
            top = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:5]
            categorical_top[col] = dict(top)

    chart_series: List[Dict[str, Any]] = []
    chart_title = f"{filename}: Summary"
    if numeric_stats:
        label_col = next((c for c in fields if c not in numeric_stats), None)
        first_metric = next(
            (c for c in numeric_stats if c.lower() not in _ID_LIKE_COLS),
            next(iter(numeric_stats)),
        )
        chart_title = f"{filename}: {first_metric}"
        for idx, r in enumerate(rows[:12]):
            try:
                val = _parse_numeric_value(r.get(first_metric) or "")
            except ValueError:
                continue
            label = (r.get(label_col) or f"Row {idx + 1}") if label_col else f"Row {idx + 1}"
            chart_series.append({"label": str(label)[:32], "value": val, "metric": first_metric})

    return {
        "filename": filename,
        "row_count": len(rows),
        "columns": fields,
        "numeric_stats": numeric_stats,
        "categorical_top": categorical_top,
        "chart": {
            "title": chart_title,
            "series": chart_series,
        }
        if chart_series
        else None,
    }


class CsvAnalyzeTool(AgentTool):
    name = "csv_analyze"
    description = "Analyze uploaded or attached CSV data cleanly (row counts, column averages, min/max, top categories, chart series)."
    risk_level = "compute_safe"
    requires_approval = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "filename_hint": {
                "type": "string",
                "description": "Optional CSV filename to load from the user's private documents.",
            }
        },
        "required": [],
    }

    async def execute(self, args: Dict[str, Any], ctx: AgentContext) -> ToolExecutionResult:
        hint = str(args.get("filename_hint") or "").strip().lower()
        target_name = ctx.inline_csv_name or "attached.csv"
        raw_csv = ctx.inline_csv_text

        if not raw_csv:
            stmt = (
                select(UserDocument)
                .where(UserDocument.user_id == ctx.user_id, UserDocument.filename.ilike("%.csv"))
                .order_by(UserDocument.created_at.desc())
                .limit(10)
            )
            docs = (await ctx.db.execute(stmt)).scalars().all()
            chosen = next(
                (d for d in docs if not hint or hint in d.filename.lower()),
                None,
            )
            if chosen:
                target_name = chosen.filename
                if chosen.raw_content:
                    raw_csv = chosen.raw_content
                else:
                    from backend.app.db.models import UserDocumentChunk

                    chunks = (
                        await ctx.db.execute(
                            select(UserDocumentChunk)
                            .where(UserDocumentChunk.document_id == chosen.id)
                            .order_by(UserDocumentChunk.chunk_index.asc())
                        )
                    ).scalars().all()
                    raw_csv = "\n".join(c.content_text for c in chunks)

        if not raw_csv:
            return ToolExecutionResult(ok=False, output="No CSV attachment or uploaded CSV document found for this user.")

        try:
            summary = summarize_csv_content(target_name, raw_csv)
            lines = [
                f"CSV File: {summary['filename']} ({summary['row_count']} rows, {len(summary['columns'])} columns)",
                f"Columns: {', '.join(summary['columns'])}",
            ]
            for col, stats in summary["numeric_stats"].items():
                lines.append(
                    f"- {col}: min={stats['min']}, max={stats['max']}, mean={stats['mean']}, median={stats['median']} (n={stats['count']})"
                )
            for col, top_map in summary["categorical_top"].items():
                top_str = ", ".join(f"{k} ({v})" for k, v in top_map.items())
                lines.append(f"- {col} top values: {top_str}")
            return ToolExecutionResult(
                ok=True,
                output="\n".join(lines),
                chart_payload=summary["chart"],
            )
        except Exception as exc:
            return ToolExecutionResult(ok=False, output=f"CSV analysis failed: {exc}")
