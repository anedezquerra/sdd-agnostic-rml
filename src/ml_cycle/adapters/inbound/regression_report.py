"""The regression task's share of the evaluate stage output: residuals artifact, plots and report sections."""

from __future__ import annotations

from typing import Any

from ml_cycle.adapters.outbound import charts, reports
from ml_cycle.core.use_cases.evaluate import EvaluationResult

ARTIFACT = ("test_residuals", "test-residuals")  # manifest kind and file name of the per-row diagnostics
PLOTS = charts.DIAGNOSTICS


def render_plot(slug: str, champion_rows: Any, layout: dict[str, Any]) -> bytes:
    return charts.render_diagnostic(slug, champion_rows, layout)


def errors_section(result: EvaluationResult) -> str:
    """Section 4: the champion's largest absolute errors."""
    esc, fmt = reports.escape, reports.metric
    headers = ["Rank", *[esc(c) for c in result.id_columns], "y\\_true", "y\\_pred", "Residual", "Absolute error",
               *[esc(c) for c in result.top_features]]
    rows = [[str(rank), *[esc(row[c]) for c in result.id_columns], fmt(row["y_true"]), fmt(row["y_pred"]),
             fmt(row["residual"]), fmt(row["abs_error"]), *[_value(row[c]) for c in result.top_features]]
            for rank, (_, row) in enumerate(result.diagnostics.worst.iterrows(), start=1)]
    source = ("permutation importance" if result.importances else "input order (permutation importance disabled)")
    return ("## 4. Worst Errors\n\n" + (reports.table(headers, rows) if rows else "No Test rows.")
            + f"\n\nThe {reports.count(len(rows))} champion Test rows with the largest absolute error. Feature "
            f"columns are the {len(result.top_features)} most important raw inputs by {source}.")


def range_section(result: EvaluationResult) -> str:
    """Section 6: Test predictions outside the training target range."""
    outside, target_range = result.diagnostics.outside_count, result.diagnostics.target_range
    share = 100.0 * outside / result.n_test if result.n_test else 0.0
    return ("## 6. Extrapolation\n\n"
            f"{reports.pct(share)} of the champion's Test predictions ({reports.count(outside)} of "
            f"{reports.count(result.n_test)}) fall outside the training target range "
            f"[{reports.metric(target_range['min'])}, {reports.metric(target_range['max'])}].")


def _value(value: Any) -> str:
    if isinstance(value, float):
        return "n/a" if value != value else reports.metric(value)
    return reports.escape(value)
