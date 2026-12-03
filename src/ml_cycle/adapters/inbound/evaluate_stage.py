"""Glue for the evaluate stage: load partitions and bundles through the manifest, evaluate, write.

Artifacts (spec §8.1, FR-EVL-03): ``<run_id>-test-residuals.parquet``, the four diagnostic figures
``<run_id>-<plot_slug>.<format>`` and ``<run_id>-evaluation-report.md``.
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
from ml_cycle.adapters.outbound.bundles import load_bundle
from ml_cycle.adapters.outbound.files import atomic_write_bytes
from ml_cycle.core.domain.estimators import load_registry, tree_estimators
from ml_cycle.core.domain.metrics import Score, metric_suite
from ml_cycle.core.domain.partitioning import CV_FOLD
from ml_cycle.core.use_cases.evaluate import EvaluatedModel, EvaluationResult, Evaluator
from ml_cycle.shared.config.loader import GENERATED, LoadedConfig, import_module_file
from ml_cycle.shared.errors import Finding, Notices, PipelineError
from ml_cycle.shared.telemetry import DailyLog

EVALUATED_ROLES = ("baseline", "champion", "baseline_champion")


def load_evaluated_bundles(bundle_artifacts: list[dict[str, Any]]) -> list[tuple[str, str, Any, dict[str, Any]]]:
    """Load the baseline and champion bundles (SEC-01 before unpickling), baseline first."""
    chosen = sorted((a for a in bundle_artifacts if a.get("role") in EVALUATED_ROLES),
                    key=lambda a: EVALUATED_ROLES.index(a["role"]))
    loaded = []
    for artifact in chosen:
        path = Path(artifact["path"])
        bundle, sha256 = load_bundle(path)
        if sha256 != artifact["sha256"]:
            raise PipelineError.of("E-RUN-006", f"artifact model_bundle ({path}) changed after stage train recorded it",
                                   artifact="model_bundle", path=str(path), expected_sha256=artifact["sha256"],
                                   actual_sha256=sha256)
        metadata = {**bundle["metadata"], "input_names": [entry["name"] for entry in bundle["input_schema"]]}
        loaded.append((metadata["model_name"], artifact["role"], bundle["pipeline"], metadata))
    return loaded


def run_evaluate_stage(loaded: LoadedConfig, manifest: dict[str, Any], entry: dict[str, Any], notices: Notices,
                       log: DailyLog, inputs: list[dict[str, Any]], writer: Any) -> EvaluationResult:
    run_id = manifest["run_id"]
    bundles = load_evaluated_bundles([a for a in inputs if a["kind"] == "model_bundle"])
    champion_meta = next(meta for _, role, _, meta in bundles if role in ("champion", "baseline_champion"))
    cfg = champion_meta["config_snapshot"]  # merged with the HITL overrides the bundles were trained with
    frames = {a["kind"]: pd.read_parquet(a["path"]) for a in inputs if a["kind"] in ("train_split", "val_split",
                                                                                   "test_split", "cv_metrics")}
    test = frames["test_split"].reset_index(drop=True)
    train_val = pd.concat([frames["train_split"].drop(columns=[CV_FOLD], errors="ignore")]
                          + ([frames["val_split"]] if "val_split" in frames else []), ignore_index=True)
    metrics_rel = cfg["paths"].get("custom_metrics_module")
    custom = import_module_file(loaded.base / metrics_rel) if metrics_rel and cfg["evaluation"].get("custom_metrics") else None
    sklearn_trees = tree_estimators(load_registry(GENERATED), "scikit-learn")
    evaluator = Evaluator(cfg, metric_suite(cfg, GENERATED, custom), notices, sklearn_trees)
    result = evaluator.run(bundles, test, train_val, frames["cv_metrics"])
    log.event("INFO", "models evaluated", run_id=run_id, stage="evaluate",
              context={"models": [m.name for m in result.models], "test_rows": result.n_test})

    residuals = result.residuals.copy()
    writer.write_frame("test_residuals", "test-residuals", residuals)
    layout = cfg.get("visual_eda", {}).get("layout", {})
    champion_rows = residuals[residuals["model_role"] == result.champion.role]
    figures: dict[str, Path] = {}
    for title, slug in renderer.DIAGNOSTICS.items():
        path = loaded.paths["figures_dir"] / f"{run_id}-{slug}.{layout.get('format', 'png')}"
        data = renderer.render_diagnostic(slug, champion_rows, layout)
        entry["artifacts"].append({"kind": "figure", "path": str(path), "sha256": atomic_write_bytes(path, data, directory=loaded.paths["figures_dir"])})
        figures[title] = path
    report = evaluation_report(loaded, manifest, cfg, result, notices, figures)
    writer.write_text("evaluation_report", loaded.paths["reports_dir"] / f"{run_id}-evaluation-report.md", report,
                      directory=loaded.paths["reports_dir"])
    return result


# ---------------------------------------------------------------------- report (report-structure.md)
class _Footnotes:
    """``n/a`` cells carry a footnote with the reason (report-structure.md, Numbers)."""

    def __init__(self) -> None:
        self.reasons: list[str] = []

    def cell(self, score: Score | float | None) -> str:
        if isinstance(score, Score):
            if score.defined:
                return reports.metric(score.value)
            reason = score.reason or "undefined"
        elif score is None or score != score:
            return "n/a"
        else:
            return reports.metric(score)
        if reason not in self.reasons:
            self.reasons.append(reason)
        return f"n/a[^{self.reasons.index(reason) + 1}]"

    def render(self) -> str:
        return "\n".join(f"[^{i + 1}]: {reports.escape(r)}" for i, r in enumerate(self.reasons))


def _level(confidence_level: float) -> str:
    return f"{100.0 * confidence_level:g}%"


def _model(result: EvaluationResult, role: str) -> EvaluatedModel:
    if role == "champion":
        return result.champion
    return next(m for m in result.models if m.role in ("baseline", "baseline_champion"))


def evaluation_report(loaded: LoadedConfig, manifest: dict[str, Any], cfg: dict[str, Any], result: EvaluationResult,
                      notices: Notices, figures: dict[str, Path]) -> str:
    esc, fmt = reports.escape, reports.metric
    primary = cfg["modeling"]["primary_metric"]
    champion = result.champion
    notes = _Footnotes()
    sections = [reports.header("Evaluation Report", cfg["project"]["name"], [
        ("Run ID", manifest["run_id"]), ("Stage", "evaluate"),
        ("Generated (UTC)", datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")),
        ("Engine version", __version__), ("Config version", str(cfg["project"]["config_version"])),
        ("Config SHA-256", manifest["config_sha256"]), ("Dataset SHA-256", manifest.get("dataset_sha256") or "n/a"),
        ("HITL overrides SHA-256", (manifest.get("hitl") or {}).get("overrides_sha256") or "none"),
        ("Rows used", reports.count(result.n_test)),
    ])]

    interval = (result.intervals or {}).get(primary)
    ci = f"[{fmt(interval.lower)}, {fmt(interval.upper)}]" if interval else "n/a"
    degradation = "n/a" if result.degradation is None else reports.pct(result.degradation)
    summary = reports.table(["Field", "Value"], [
        ["Champion", f"{esc(champion.name)} ({esc(champion.role)})"], ["Primary metric", esc(primary)],
        ["Champion Test score", notes.cell(champion.test[primary])],
        [f"Champion Test {_level(result.confidence_level)} CI", ci],
        [f"Selection score ({result.selection_kind})", notes.cell(result.selection_score)],
        ["Test worse than selection by", degradation],
        ["Test rows", reports.count(result.n_test)],
    ])
    threshold = float(cfg["evaluation"].get("degradation_warning_pct", 20.0))
    if result.degradation is not None and result.degradation > threshold:
        verdict = (f"Warning (W-EVL-003): the Test {esc(primary)} is {result.degradation:.1f}% worse than the selection "
                   f"score, above the {threshold:.1f}% threshold; possible overfitting or distribution shift.")
    else:
        verdict = f"The Test {esc(primary)} is within {threshold:.1f}% of the selection score."
    sections.append("## 1. Summary\n\n" + summary + "\n\n" + verdict)

    level = _level(result.confidence_level)
    headers = ["Metric", "Baseline Train+Val", "Baseline CV", "Baseline Test", "Champion Train+Val", "Champion CV",
               "Champion Test", f"Champion Test {level} CI"]
    baseline = _model(result, "baseline")
    rows = []
    for metric in result.metrics:
        found = (result.intervals or {}).get(metric)
        rows.append([esc(metric), notes.cell(baseline.train_val[metric]), notes.cell(baseline.selection[metric]),
                     notes.cell(baseline.test[metric]), notes.cell(champion.train_val[metric]),
                     notes.cell(champion.selection[metric]), notes.cell(champion.test[metric]),
                     f"[{fmt(found.lower)}, {fmt(found.upper)}]" if found else "n/a"])
    if result.intervals is None:
        about = result.interval_note or "Confidence intervals were not computed."
    else:
        skipped = {m: i.skipped for m, i in result.intervals.items() if i is not None and i.skipped}
        about = (f"Confidence intervals: {level} percentile bootstrap of the champion's Test rows, "
                 f"{reports.count(result.n_resamples)} resamples with replacement, random\\_state "
                 f"{cfg['project']['random_state']}.")
        if skipped:
            about += " Resamples skipped because the metric was undefined: " + ", ".join(
                f"{esc(m)} {reports.count(n)}" for m, n in skipped.items()) + "."
    cv_note = ("CV columns are the mean over the cross-validation folds from the cv metrics file."
               if result.selection_kind == "CV mean" else "CV columns are the validation-set scores from the cv metrics file.")
    footnotes = ("\n\n" + notes.render()) if notes.reasons else ""
    sections.append("## 2. Metrics\n\n" + reports.table(headers, rows) + "\n\n" + about + " " + cv_note
                    + " Train+Val columns are in-sample scores of the persisted (refitted) bundles." + footnotes)

    reports_dir = loaded.paths["reports_dir"]
    plots = []
    for title, path in figures.items():
        link = Path(os.path.relpath(path, reports_dir)).as_posix()
        plots.append(f"### {title}\n\n![{esc(title)}]({link})")
    sections.append("## 3. Diagnostic Plots\n\n" + "\n\n".join(plots))

    worst = result.worst
    headers = ["Rank", *[esc(c) for c in result.id_columns], "y\\_true", "y\\_pred", "Residual", "Absolute error",
               *[esc(c) for c in result.top_features]]
    rows = []
    for rank, (_, row) in enumerate(worst.iterrows(), start=1):
        rows.append([str(rank), *[esc(row[c]) for c in result.id_columns], fmt(row["y_true"]), fmt(row["y_pred"]),
                     fmt(row["residual"]), fmt(row["abs_error"]), *[_value(row[c]) for c in result.top_features]])
    source = ("permutation importance" if result.importances else "input order (permutation importance disabled)")
    sections.append("## 4. Worst Errors\n\n" + (reports.table(headers, rows) if rows else "No Test rows.")
                    + f"\n\nThe {reports.count(len(rows))} champion Test rows with the largest absolute error. Feature "
                    f"columns are the {len(result.top_features)} most important raw inputs by {source}.")

    if result.importances is None:
        importance = "Permutation importance is disabled (compute\\_permutation\\_importance is false)."
    else:
        importance = (f"Permutation importance on the Test rows: loss of {esc(primary)} when one raw input column is "
                      f"shuffled ({reports.count(5)} seeded repeats), mean ± std.\n\n" + reports.table(
                          ["Feature", "Mean", "Std"],
                          [[esc(i.column), fmt(i.mean), fmt(i.std)] for i in result.importances]))
    if result.shap is not None:
        importance += ("\n\nSHAP summary (mean |SHAP| per transformed feature, on the model's target scale):\n\n"
                       + reports.table(["Feature", "Mean abs SHAP"], [[esc(n), fmt(v)] for n, v in result.shap]))
    elif result.shap_note:
        importance += "\n\n" + esc(result.shap_note)
    sections.append("## 5. Feature Importance\n\n" + importance)

    share = 100.0 * result.outside_count / result.n_test if result.n_test else 0.0
    sections.append("## 6. Extrapolation\n\n" + (
        f"{reports.pct(share)} of the champion's Test predictions ({reports.count(result.outside_count)} of "
        f"{reports.count(result.n_test)}) fall outside the training target range [{fmt(result.target_range['min'])}, "
        f"{fmt(result.target_range['max'])}]."))

    leakage: list[Finding] = [f for f in loaded.notices.items if f.code in reports.LEAKAGE_CODES]
    sections.append(reports.leakage_section(leakage))
    sections.append(reports.notices_section(notices.items))
    return "\n\n".join(sections) + "\n"


def _value(value: Any) -> str:
    if isinstance(value, float):
        return "n/a" if value != value else reports.metric(value)
    return reports.escape(value)

