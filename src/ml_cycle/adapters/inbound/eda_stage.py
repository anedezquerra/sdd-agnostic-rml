"""Glue for the eda stage: load the analysed partitions through the manifest, analyse, render, write.

Artifacts (spec §8.1, FR-EDA-05, FR-VIS-03): ``<run_id>-eda-summary.parquet``, one ``<run_id>-<chart_slug>.<format>``
per rendered chart and ``<run_id>-eda-report.md``.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ml_cycle import __version__
from ml_cycle.adapters.outbound import charts as renderer
from ml_cycle.adapters.outbound import reports
from ml_cycle.adapters.outbound.files import atomic_write_bytes, parquet_metadata
from ml_cycle.adapters.outbound.plugins import register_file
from ml_cycle.core.domain.charts import load_matrix
from ml_cycle.core.use_cases.eda import EdaResult, run_eda
from ml_cycle.core.use_cases.validate import OUT_OF_RANGE_KEY, QUALITY_KEY
from ml_cycle.shared.config.loader import GENERATED, LoadedConfig
from ml_cycle.shared.errors import Finding, Notices
from ml_cycle.shared.telemetry import DailyLog

PARTITION_NAMES = {"train_split": "Train", "val_split": "Validation", "test_split": "Test"}


def run_eda_stage(loaded: LoadedConfig, manifest: dict[str, Any], entry: dict[str, Any], notices: Notices,
                  log: DailyLog, inputs: list[dict[str, Any]], writer: Any) -> EdaResult:
    run_id, cfg = manifest["run_id"], loaded.cfg
    if cfg.get("analytic_eda", {}).get("include_test_rows"):
        notices.add("W-LEAK-002", "analytic_eda.include_test_rows is true: EDA analyses the Test partition",
                    variable="Test partition")
    frames = {a["kind"]: pd.read_parquet(a["path"]) for a in inputs}
    out_of_range: dict[str, int] = {}
    quality: dict[str, Any] | None = None
    for artifact in inputs:
        for name, n in (parquet_metadata(Path(artifact["path"]), OUT_OF_RANGE_KEY) or {}).items():
            out_of_range[name] = out_of_range.get(name, 0) + int(n)
        quality = quality or parquet_metadata(Path(artifact["path"]), QUALITY_KEY)
    plugin_module = None
    fe = cfg.get("feature_engineering") or {}
    if fe.get("plugins_module") and any(d["operation"] == "plugin" for d in fe.get("derived_features", [])):
        plugin_module, _ = register_file(loaded.base / fe["plugins_module"])

    result = run_eda(frames, cfg, notices, plugin_module, out_of_range, load_matrix(GENERATED))
    summary = result.summary.copy()
    writer.write_frame("eda_summary", "eda-summary", summary)

    layout = cfg.get("visual_eda", {}).get("layout", {})
    method = cfg.get("analytic_eda", {}).get("collinearity", {}).get("correlation_method", "spearman")
    figures_dir = loaded.paths["figures_dir"]
    figures: dict[str, Path] = {}
    for plan in result.charts:
        context = {"chart": plan.slug, "plot_type": plan.plot_type}
        if plan.skip_code:
            notices.add(plan.skip_code, f"chart {plan.slug} skipped: {plan.skip_reason}", **context)
            continue
        if plan.subsample is not None:
            notices.add("I-VIS-001", f"chart {plan.slug}: {len(result.frame):,} rows exceed max_plot_rows "
                        f"{layout.get('max_plot_rows', 50000):,}; rendered as {plan.rendering}", **context)
        path = figures_dir / f"{run_id}-{plan.slug}.{layout.get('format', 'png')}"
        data = renderer.render(plan, result.frame, layout, method)
        entry["artifacts"].append({"kind": "figure", "path": str(path), "sha256": atomic_write_bytes(path, data, directory=figures_dir)})
        figures[plan.slug] = path
        log.event("INFO", "chart rendered", run_id=run_id, stage="eda", context={
            **context, "file": path.name, "rendering": plan.rendering, "categories": plan.categories,
            "subsample_rows": None if plan.subsample is None else len(plan.subsample),
            "subsample_sha256": plan.subsample_sha256})

    partitions = [PARTITION_NAMES[k] for k in ("train_split", "val_split", "test_split") if k in frames]
    if "val_split" not in frames:  # under CV the train partition holds every Train+Val row, with its fold numbers
        partitions[0] = "Train+Val (cross-validation folds)"
    report = eda_report(loaded, manifest, result, notices, quality, partitions, figures)
    writer.write_text("eda_report", loaded.paths["reports_dir"] / f"{run_id}-eda-report.md", report,
                      directory=loaded.paths["reports_dir"])
    return result


# ---------------------------------------------------------------------- report (report-structure.md)
def _float(value: Any, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    if value == float("inf"):
        return "inf"
    return f"{value:.{digits}f}"


def _p_value(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}" if value >= 1e-4 else f"{value:.4e}"


def _findings(result: EdaResult) -> list[str]:
    """The three most important findings, by a fixed priority."""
    s, esc = result.summary, reports.escape
    found = []
    drop = s.loc[s["missingness_recommendation"] == "drop_variable", "variable"].tolist()
    if drop:
        found.append(f"Missingness above the drop threshold: {', '.join(esc(v) for v in drop)}.")
    if result.target.recommendation:
        found.append(f"The target is skewed (skewness {_float(result.target.skewness)}); consider target\\_transform "
                     f"{result.target.recommendation}.")
    if result.pairs:
        a, b, r = result.pairs[0]
        more = f" and {len(result.pairs) - 1} more" if len(result.pairs) > 1 else ""
        found.append(f"Highly correlated pair: {esc(a)} / {esc(b)} ({_float(r)}){more}.")
    impute = s.loc[s["missingness_recommendation"] == "analyze_imputation", "variable"].tolist()
    if impute:
        found.append(f"Missingness to review for imputation: {', '.join(esc(v) for v in impute)}.")
    ranked = s.dropna(subset=["mutual_info_with_target"]).sort_values("mutual_info_with_target", ascending=False, kind="stable")
    if len(ranked):
        top = ranked.iloc[0]
        found.append(f"Strongest association with the target: {esc(top['variable'])} "
                     f"(mutual information {_float(top['mutual_info_with_target'])}).")
    if result.target.warnings and not result.target.recommendation:
        found.append(result.target.warnings[0])
    return found[:3] or ["No notable findings."]


RARE_LABELS_SHOWN = 10


def _rare_categories(cfg: dict[str, Any], frame: pd.DataFrame) -> list[list[str]]:
    """Rows of the rare-category table: categorical variables with labels below rare_category_min_freq.

    Labels are data-derived, so they are escaped (SEC-08); at most RARE_LABELS_SHOWN are listed per variable.
    """
    rows = []
    for var in cfg["variables"]:
        threshold = var.get("rare_category_min_freq") or 0.0
        if var.get("type") != "categorical" or not threshold or var["name"] not in frame.columns:
            continue
        shares = frame[var["name"]].dropna().astype(str).value_counts(normalize=True, sort=False)
        rare = sorted(shares[shares < threshold].index)
        if rare:
            shown = ", ".join(reports.escape(label) for label in rare[:RARE_LABELS_SHOWN])
            more = f" and {len(rare) - RARE_LABELS_SHOWN} more" if len(rare) > RARE_LABELS_SHOWN else ""
            rows.append([reports.escape(var["name"]), reports.count(len(rare)), shown + more,
                         "grouped as rare in training" if var.get("encoding", "onehot") == "onehot" else "none"])
    return rows


def _rare_table(cfg: dict[str, Any], frame: pd.DataFrame) -> str:
    rows = _rare_categories(cfg, frame)
    if not rows:
        return ""
    return "\n\n" + reports.table(["Variable", "Rare categories", "Labels", "Training action"], rows)


def eda_report(loaded: LoadedConfig, manifest: dict[str, Any], result: EdaResult, notices: Notices,
               quality: dict[str, Any] | None, partitions: list[str], figures: dict[str, Path]) -> str:
    cfg, esc, count, pct = loaded.cfg, reports.escape, reports.count, reports.pct
    s = result.summary
    n_rows = len(result.frame)
    sections = [reports.header("EDA Report", cfg["project"]["name"], [
        ("Run ID", manifest["run_id"]), ("Stage", "eda"),
        ("Generated (UTC)", datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")),
        ("Engine version", __version__), ("Config version", str(cfg["project"]["config_version"])),
        ("Config SHA-256", manifest["config_sha256"]), ("Dataset SHA-256", manifest.get("dataset_sha256") or "n/a"),
        ("HITL overrides SHA-256", "none"), ("Rows analysed", count(n_rows)),
    ])]

    declared = sum(1 for c in result.columns if not c.derived)
    derived = len(result.columns) - declared
    sections.append("## 1. Summary\n\n" + reports.table(["Field", "Value"], [
        ["Partitions analysed", " + ".join(partitions)],
        ["Rows analysed", count(n_rows)],
        ["Variables", f"{count(declared)} declared, {count(derived)} derived"],
    ]) + "\n\n" + "\n".join(f"{i}. {text}" for i, text in enumerate(_findings(result), start=1)))

    quality_rows, dataset = [], ""
    if quality:
        for v in quality["variables"]:
            analysed = s.loc[s["variable"] == v["name"], "n_out_of_range"]
            oor = analysed.iloc[0] if len(analysed) else None
            quality_rows.append([esc(v["name"]), count(v["sentinels"]), count(v["unparseable"]), count(v["infinite"]),
                                 count(v["undeclared_category"]), "n/a" if oor is None or pd.isna(oor) else count(int(oor)),
                                 esc(v["out_of_range_action"] or "none")])
        dataset = reports.table(["Check", "Result"], [
            ["Input rows", count(quality["rows_in"])], ["Validated rows", count(quality["rows_out"])],
            ["Exact duplicate rows dropped", count(quality["exact_duplicates"])],
            ["Duplicate primary keys", count(quality["pk_duplicates"])],
            ["Null primary keys", count(quality["pk_nulls"])],
            ["Rows dropped for a missing target", count(quality["missing_target"])],
        ])
    sections.append("## 2. Data Quality\n\n" + (
        "Sentinel, unparseable, infinite and undeclared-category counts cover the whole input as cleaned by the "
        "validate stage; out-of-range counts cover the analysed rows, before the action was applied.\n\n"
        + reports.table(["Variable", "Sentinels", "Unparseable", "Infinite", "Undeclared categories", "Out of range",
                         "Out-of-range action"], quality_rows) + "\n\n" + dataset
        if quality else "The validate stage recorded no data-quality counts for these partitions.")
        + _rare_table(cfg, result.frame))

    triage = s.sort_values("missing_pct", ascending=False, kind="stable")
    sections.append("## 3. Missingness Triage\n\n" + reports.table(
        ["Variable", "Missing", "Missing %", "Recommendation"],
        [[esc(r.variable), count(int(r.n_missing)), pct(r.missing_pct), esc(r.missingness_recommendation)]
         for r in triage.itertuples()]))

    action = cfg.get("analytic_eda", {}).get("outlier_detection", {}).get("training_action", "flag_only")
    outliers = s.dropna(subset=["n_outliers_composite"])
    sections.append("## 4. Outliers\n\n" + (reports.table(
        ["Variable", "Composite outliers", "Outlier %", "Training action"],
        [[esc(r.variable), count(int(r.n_outliers_composite)), pct(r.outlier_pct), esc(action)]
         for r in outliers.itertuples()]) if len(outliers) else "No numerical independent variables to score."))

    t = result.target
    body = reports.table(["Field", "Value"], [
        ["Target", esc(result.target_name)], ["Skewness", _float(t.skewness)],
        ["Excess kurtosis", _float(t.excess_kurtosis)], ["Zero inflation", pct(t.zero_inflation_pct)],
        ["Normality test", esc(t.normality_test)], ["Normality p-value", _p_value(t.normality_p_value)],
    ])
    body += "\n\n" + reports.table(["Quantile bin", "Lower", "Upper", "Share"], [
        [str(b["bin"]), _float(b["lower"]), _float(b["upper"]), pct(b["share_pct"])] for b in t.bins])
    if t.warnings:
        body += "\n\n" + "\n".join(f"* Warning: {esc(w)}" for w in t.warnings)
    if t.recommendation:
        alternative = " (or box-cox)" if t.recommendation == "log1p" else ""
        body += (f"\n\nRecommendation: the target is skewed and target\\_transform is none; set target\\_transform "
                 f"to {t.recommendation}{alternative}.")
    sections.append("## 5. Target Diagnostics\n\n" + body)

    association = s.loc[s["dependency"].eq("independent") & (s["mutual_info_with_target"].notna()
                                                             | s["pearson_with_target"].notna())]
    association = association.assign(_mi=association["mutual_info_with_target"].fillna(-1.0)).sort_values(
        "_mi", ascending=False, kind="stable")
    sections.append("## 6. Feature–Target Association\n\n" + (reports.table(
        ["Variable", "Pearson", "Spearman", "Mutual information"],
        [[esc(r.variable), _float(r.pearson_with_target), _float(r.spearman_with_target),
          _float(r.mutual_info_with_target)] for r in association.itertuples()])
        if len(association) else "No independent features to rank."))

    collinearity = cfg.get("analytic_eda", {}).get("collinearity", {})
    threshold = float(collinearity.get("high_corr_threshold", 0.9))
    pairs = (reports.table(["Variable A", "Variable B", "Correlation"],
                           [[esc(a), esc(b), _float(r)] for a, b, r in result.pairs])
             if result.pairs else f"No pair exceeds the {esc(collinearity.get('correlation_method', 'spearman'))} "
                                  f"correlation threshold of {threshold:.2f}.")
    if collinearity.get("compute_vif", True):
        limit = float(collinearity.get("vif_threshold", 10.0))
        rows = s.dropna(subset=["vif"])
        vif = reports.table(["Variable", "VIF", "Above threshold"],
                            [[esc(r.variable), _float(r.vif), "yes" if r.vif > limit else "no"] for r in rows.itertuples()]) \
            if len(rows) else "VIF could not be computed (fewer than two non-constant numerical features)."
    else:
        vif = "VIF disabled (compute\\_vif: false)."
    sections.append("## 7. Collinearity\n\n" + pairs + "\n\n" + vif)

    charts = []
    for plan in result.charts:
        alt = esc(f"{plan.plot_type} of {', '.join(plan.names)}")
        if plan.slug in figures:
            link = Path(os.path.relpath(figures[plan.slug], loaded.paths["reports_dir"])).as_posix()
            text = f"![{alt}]({link})"
            if plan.rendering != "standard":
                text += f"\n\nRendered as {plan.rendering.replace('_', ' ')} (I-VIS-001)."
        else:
            text = f"Skipped ({plan.skip_code}): {esc(plan.skip_reason)}."
        charts.append(f"### {esc(plan.slug)}\n\n{text}")
    sections.append("## 8. Charts\n\n" + ("\n\n".join(charts) if charts else "No charts are declared."))

    leakage: list[Finding] = [f for f in loaded.notices.items + notices.items if f.code in reports.LEAKAGE_CODES]
    sections.append(reports.leakage_section(leakage))
    sections.append(reports.notices_section(notices.items))
    return "\n\n".join(sections) + "\n"
