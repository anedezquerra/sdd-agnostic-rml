"""EDA-stage steps (spec §5): setup, outcomes, winsorization and HITL."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from harness import (
    _ARTIFACT_DIRS,
    _OUTLIER_DESIGNS,
    _RENDERINGS,
    ROOT,
    Project,
    _add_chart,
    _analysed,
    _champion,
    _chart_events,
    _contract_columns,
    _cv,
    _declared_charts,
    _eda_artifacts,
    _eda_report,
    _eda_section,
    _eda_summary,
    _held_ids,
    _hitl_rows,
    _hitl_set,
    _matches,
    _partition,
    _result,
    _sha,
    _special_scores,
    _summary_row,
    _train_artifacts,
    _winsorizer,
    _write_hitl,
    cat,
    lit,
    s,
)
from pytest_bdd import step
from steps_train import _excluded


@step(cat("a univariate chart {plot:string} for {name:string}"))
def _univariate_chart(project: Project, plot: str, name: str) -> None:
    _add_chart(project, "univariate", {"variables": [s(name)], "plot_type": s(plot)})


@step(cat("a bivariate chart {plot:string} with x {x:string} and y {y:string}"))
def _bivariate_chart(project: Project, plot: str, x: str, y: str) -> None:
    _add_chart(project, "bivariate", {"x": s(x), "y": s(y), "plot_type": s(plot)})


@step(cat("the column {col:string} has only {n:int} non-missing values"))
def _only_present(project: Project, col: str, n: str) -> None:
    frame = project.data()
    frame[s(col)] = frame[s(col)].astype(object)
    frame.loc[int(n):, s(col)] = ""


@step(cat("a value of {col:string} is flagged only by {methods:string}"))
def _flagged_only_by(project: Project, col: str, methods: str) -> None:
    wanted = frozenset(m.strip() for m in re.split(r",|\band\b", s(methods)) if m.strip())
    design, special = _OUTLIER_DESIGNS[wanted]
    frame = project.data()
    values = design(len(frame))
    np.random.default_rng(1).shuffle(values)
    held = _held_ids(project)
    row = next(i for i in frame.index[10:] if frame.loc[i, "record_id"] not in held)
    values[row] = special
    frame[s(col)] = values
    project.special = {"col": s(col), "record_id": frame.loc[row, "record_id"], "methods": wanted}


@step(cat("its composite score is {score:number}"))
def _composite_score(project: Project, score: str) -> None:
    assert _special_scores(project)[0] == pytest.approx(float(score))


@step(cat("it is (?P<flag>flagged|not flagged) as a composite outlier with cutoff {cutoff:number}"))
def _flagged(project: Project, flag: str, cutoff: str) -> None:
    assert project.cfg["analytic_eda"]["outlier_detection"]["combined_score_cutoff"] == pytest.approx(float(cutoff))
    assert _special_scores(project)[1] == (flag == "flagged")


@step(cat("the target {col:string} has skewness {skew:number} and all values are (?P<sign>strictly positive|including zero)"))
@step(cat("the target {col:string} has skewness {skew:number}"))
def _skewed_target(project: Project, col: str, skew: str, sign: str = "strictly positive") -> None:
    from scipy import stats

    frame = project.data()
    shape = (2 / float(skew)) ** 2  # the skewness of a gamma distribution is 2 / sqrt(shape)
    values = 100 * stats.gamma.ppf((np.arange(len(frame)) + 0.5) / len(frame), shape)
    if sign == "including zero":
        values[np.argsort(values)[: len(values) // 20]] = 0.0  # the smallest 5% become 0
    np.random.default_rng(2).shuffle(values)
    frame[s(col)] = values


@step(cat("the test partition contains the value {value:number} for {col:string} which is an outlier relative to the training rows"))
def _test_outlier(project: Project, value: str, col: str) -> None:
    frame = project.data()
    held = _held_ids(project)
    row = next(i for i in frame.index if frame.loc[i, "record_id"] in held)
    frame[s(col)] = frame[s(col)].astype(object)
    frame.loc[row, s(col)] = float(value)
    project.special = {"col": s(col), "record_id": frame.loc[row, "record_id"], "value": float(value)}


@step(cat("the EDA summary row for {name:string} has vif above {limit:number}"))
def _vif_above(project: Project, name: str, limit: str) -> None:
    assert _summary_row(project, s(name))["vif"] > float(limit)


@step(cat("the EDA summary row for {name:string} lists {partner:string} in high_corr_partners"))
def _partner(project: Project, name: str, partner: str) -> None:
    assert s(partner) in list(_summary_row(project, s(name))["high_corr_partners"])


@step(cat("the EDA summary row for {name:string} has {col:string} {value:value}"))
def _summary_value(project: Project, name: str, col: str, value: str) -> None:
    actual = _summary_row(project, s(name))[s(col)]
    assert _matches(actual, lit(value)), (s(name), s(col), actual)


@step(cat("the EDA summary has a row for {name:string}"))
def _summary_has(project: Project, name: str) -> None:
    _summary_row(project, s(name))


@step(cat("the EDA summary n_rows equals the number of (?P<which>Train+Val|validated) rows"))
def _summary_rows(project: Project, which: str) -> None:
    expected = len(project.snapshot()) if which == "validated" else len(_analysed(project))
    if which != "validated":
        assert expected < len(project.snapshot())
    assert set(_eda_summary(project)["n_rows"]) == {expected}


@step(cat("the vif column of the EDA summary is null for every row"))
def _vif_null(project: Project) -> None:
    assert _eda_summary(project)["vif"].isna().all()


@step(cat("the EDA report recommends the target transform {name:string}"))
def _recommends(project: Project, name: str) -> None:
    section = _eda_section(project, "## 5. Target Diagnostics")
    found = re.findall(r"set target\\_transform to ([\w-]+)", section)
    assert found == [s(name)], (found, section)


@step(cat("the EDA report contains no target transform recommendation"))
def _no_recommendation(project: Project) -> None:
    section = _eda_section(project, "## 5. Target Diagnostics")
    assert "Recommendation:" not in section, section
    assert any(w.startswith("Skewness") for w in re.findall(r"\* Warning: (.*)", section)), section  # skewed, no advice


@step(cat("the EDA report Target Diagnostics section contains a zero-inflation warning"))
def _zero_warning(project: Project) -> None:
    assert "Warning: Zero inflation" in _eda_section(project, "## 5. Target Diagnostics")


@step(cat("the EDA report lists every target decile holding less than {pct:number} of rows"))
def _sparse_deciles(project: Project, pct: str) -> None:
    target = next(v["name"] for v in project.cfg["variables"] if v["dependency"] == "dependent")
    values = _analysed(project)[target].dropna().to_numpy(dtype=float)
    edges = np.quantile(values, np.linspace(0, 1, 11))
    shares = 100 * np.bincount(np.searchsorted(edges[1:-1], values, side="right"), minlength=10) / len(values)
    expected = [i + 1 for i, share in enumerate(shares) if share < float(pct.rstrip("%"))]
    assert expected, shares
    section = _eda_section(project, "## 5. Target Diagnostics")
    found = re.search(r"Sparse quantile bins \\\(below [\d.]+% of rows\\\): ([\d, ]+)\.", section)  # SEC-08 escaping
    assert found and [int(b) for b in found.group(1).split(", ")] == expected, (expected, section)


@step(cat("the EDA report shows a {test:string} p-value for the target"))
def _normality(project: Project, test: str) -> None:
    section = _eda_section(project, "## 5. Target Diagnostics")
    assert f"| Normality test | {s(test)} |" in section, section
    assert re.search(r"\| Normality p-value \| \d\.\d{4}(e[+-]\d+)? \|", section), section


@step(cat("the EDA report contains a feature-to-target ranking by Pearson, Spearman and mutual information"))
def _ranking(project: Project) -> None:
    section = _eda_section(project, "## 6. Feature–Target Association")
    assert "| Variable | Pearson | Spearman | Mutual information |" in section
    summary = _eda_summary(project).dropna(subset=["mutual_info_with_target"])
    expected = summary.sort_values("mutual_info_with_target", ascending=False, kind="stable")["variable"].tolist()
    rows = [line.strip("| ").split(" | ")[0].replace("\\", "") for line in section.splitlines() if line.startswith("|")][2:]
    assert rows[: len(expected)] == expected, (rows, expected)


@step(cat("the file {name:string} conforms to {contract:string}"))
def _conforms(project: Project, name: str, contract: str) -> None:
    run_id = project.manifest()["run_id"]
    frame = pd.read_parquet(project.root / project.cfg["paths"]["temp_parquet_dir"] / s(name).replace("<run_id>", run_id))
    ids = [v["name"] for v in project.cfg["variables"] if v.get("type") == "id"]
    columns = _contract_columns(ROOT / s(contract), ids)
    assert list(frame.columns) == [c for c, _, _ in columns], list(frame.columns)
    for column, kind, nullable in columns:
        series = frame[column]
        if not nullable:
            assert series.notna().all(), column
        present = series.dropna()
        if kind == "int64":
            assert pd.api.types.is_integer_dtype(series.dtype), (column, series.dtype)
        elif kind == "float64":
            assert pd.api.types.is_float_dtype(series.dtype), (column, series.dtype)
        elif kind == "string":
            assert all(isinstance(v, str) for v in present), column
        elif kind == "int16":
            assert series.dtype == "int16", (column, series.dtype)
        elif kind == "bool":
            assert pd.api.types.is_bool_dtype(series.dtype), (column, series.dtype)
        elif kind.startswith("list<"):
            assert all(all(isinstance(i, str) for i in v) for v in present), column
    if "variable" in frame.columns:
        declared = [v["name"] for v in project.cfg["variables"]]
        assert list(frame["variable"])[: len(declared)] == declared


@step(cat("the Leakage Audit Warning of the EDA report mentions the Test rows"))
def _mentions_test(project: Project) -> None:
    section = _eda_report(project).split("## Leakage Audit Warning", 1)[1].split("## Run Notices")[0]
    assert "W-LEAK-002" in section and "Test rows analysed" in section, section


@step(cat("figures_dir contains exactly one figure per declared chart of the run"))
def _one_figure_each(project: Project) -> None:
    run_id = project.manifest()["run_id"]
    figures = sorted(p.name for p in (project.root / project.cfg["paths"]["figures_dir"]).glob(f"{run_id}-*"))
    assert len(figures) == len(_declared_charts(project)) == len(_eda_artifacts(project, "figure")), figures


@step(cat("each figure is embedded in the EDA report through a relative link"))
def _embedded(project: Project) -> None:
    (artifact,) = _eda_artifacts(project, "eda_report")
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", _eda_report(project))
    assert all(not Path(link).is_absolute() and "://" not in link for link in links), links
    targets = {(Path(artifact["path"]).parent / link).resolve() for link in links}
    assert targets == {Path(a["path"]).resolve() for a in _eda_artifacts(project, "figure")}, links


@step(cat("every other declared chart is rendered"))
def _others_rendered(project: Project) -> None:
    skipped = [e for e in project.latest_events() if e.get("code") in ("W-VIS-001", "W-VIS-002")]
    assert len(skipped) == 1 and len(_chart_events(project)) == len(_declared_charts(project)) - 1, skipped


@step(cat("the {plot:string} chart is rendered as (?P<how>a hexbin with a regression line|a boxplot with a subsampled strip layer|a hexbin per facet)"))
def _rendered_as(project: Project, plot: str, how: str) -> None:
    events = [e["context"] for e in _chart_events(project) if e["context"]["plot_type"] == s(plot)]
    limit = project.cfg["visual_eda"]["layout"]["max_plot_rows"]
    assert events and all(e["rendering"] == _RENDERINGS[how] and 0 < e["subsample_rows"] <= limit for e in events), events


@step(cat("the subsampled rows used for every fallback chart are identical in both runs"))
def _same_subsamples(project: Project) -> None:
    runs = [run_id for _, run_id in project.seeded_runs]
    assert len(set(runs)) == 2
    events = _chart_events(project, project.events())
    by_run = [{e["context"]["chart"]: e["context"]["subsample_sha256"] for e in events
               if e.get("run_id") == run_id and e["context"]["subsample_sha256"]} for run_id in runs]
    assert by_run[0] and by_run[0] == by_run[1], by_run


@step(cat("every figure is a {fmt:string} file of {w:number} by {h:number} inches"))
def _figure_size(project: Project, fmt: str, w: str, h: str) -> None:
    dpi = float(project.cfg["visual_eda"]["layout"]["dpi"])
    figures = [Path(a["path"]) for a in _eda_artifacts(project, "figure")]
    assert figures
    points = (float(w) * 72, float(h) * 72)
    for path in figures:
        assert path.suffix == f".{s(fmt)}", path
        data = path.read_bytes()
        if s(fmt) == "png":
            from PIL import Image

            with Image.open(path) as image:
                assert image.size == (round(float(w) * dpi), round(float(h) * dpi)), image.size
        elif s(fmt) == "svg":
            size = re.search(rb'<svg[^>]*width="([\d.]+)pt" height="([\d.]+)pt"', data)
            assert size and (float(size.group(1)), float(size.group(2))) == points, path
        else:
            box = re.search(rb"/MediaBox \[ ?0 0 ([\d.]+) ([\d.]+) ?\]", data)
            assert box and (float(box.group(1)), float(box.group(2))) == points, path


@step(cat("every raster figure has {dpi:int} dpi"))
def _figure_dpi(project: Project, dpi: str) -> None:
    from PIL import Image

    for a in _eda_artifacts(project, "figure"):
        if a["path"].endswith(".png"):
            with Image.open(a["path"]) as image:
                assert tuple(round(v) for v in image.info["dpi"]) == (int(dpi), int(dpi)), image.info


@step(cat("the figure is named {name:string}"))
def _figure_named(project: Project, name: str) -> None:
    expected = s(name).replace("<run_id>", project.manifest()["run_id"])
    assert expected in [Path(a["path"]).name for a in _eda_artifacts(project, "figure")]
    project.figure = project.root / project.cfg["paths"]["figures_dir"] / expected


@step(cat("the figure is inside figures_dir"))
def _figure_inside(project: Project) -> None:
    figures_dir = (project.root / project.cfg["paths"]["figures_dir"]).resolve()
    assert project.figure.is_file() and project.figure.resolve().parent == figures_dir


@step(cat("the chart shows {n:int} categories and one {other:string} bar"))
def _capped(project: Project, n: str, other: str) -> None:
    (chart,) = [e["context"] for e in _chart_events(project) if e["context"]["chart"] == "bar_count-region_code"]
    shown = chart["categories"]["variables"]
    assert len(shown) == int(n) + 1 and shown[-1] == s(other) and s(other) not in shown[:-1], shown


@step(cat("every file the run wrote is inside its configured directory"))
def _inside_dirs(project: Project) -> None:
    for stage in project.manifest()["stages"].values():
        for artifact in stage.get("artifacts", []):
            key = _ARTIFACT_DIRS.get(artifact["kind"], "temp_parquet_dir")
            assert Path(artifact["path"]).resolve().parent == (project.root / project.cfg["paths"][key]).resolve(), artifact
    allowed = [(project.root / d).resolve() for d in ("artifacts", "logs", "data", "plugins")]
    for path in project.tmp.rglob("*"):
        if path.is_file() and not path.relative_to(project.tmp).parts[0].startswith("twin"):
            resolved = path.resolve()
            assert resolved == project.config_path().resolve() or any(a in resolved.parents for a in allowed), path


@step(cat("the fitted winsorizer bounds equal the outlier thresholds computed on the training rows"))
def _winsor_bounds(project: Project) -> None:
    from ml_cycle.core.domain import eda as eda_domain

    low, high = _winsorizer(project).bounds_["sensor_temp_c"]
    x = _analysed(project)["sensor_temp_c"].to_numpy(dtype=float)  # the bundle is refitted on all Train+Val rows
    flagged = eda_domain.composite_outliers(x, project.cfg["analytic_eda"]["outlier_detection"])
    present = np.isfinite(x)
    assert flagged.any() and ((x[present] < low) | (x[present] > high)).tolist() == flagged[present].tolist()


@step(cat("the fitted pipeline clips test values with those bounds"))
def _winsor_clips(project: Project) -> None:
    value = project.special["value"]
    assert value in set(_partition(project, "test")["sensor_temp_c"])
    winsorizer = _winsorizer(project)
    high = winsorizer.bounds_["sensor_temp_c"][1]
    assert high < value
    assert winsorizer.transform(pd.DataFrame({"sensor_temp_c": [value]}))["sensor_temp_c"].iloc[0] == pytest.approx(high)


@step(cat("the fitted pipeline contains a winsorizer"))
def _has_winsorizer(project: Project) -> None:
    assert "Winsorizer" in repr(_champion(project)["pipeline"].named_steps["preprocess"].column_transformer_)


@step(cat("the fitted imputer for {name:string} (?P<kind>uses the median|is a KNN imputer)"))
def _imputer_kind(project: Project, name: str, kind: str) -> None:
    imputer = _champion(project)["pipeline"].named_steps["preprocess"].fitted(s(name)).named_steps["impute"]
    if kind == "is a KNN imputer":
        assert type(imputer).__name__ == "KNNImputer", imputer
    else:
        assert type(imputer).__name__ == "SimpleImputer" and imputer.strategy == "median", imputer


@step(cat("{name:string} is excluded from X"))
def _excluded_short(project: Project, name: str) -> None:
    _excluded(project, name)


@step(cat("no Optuna study ran"))
def _no_study(project: Project) -> None:
    result = _result(project)
    assert not result.tuning_enabled and not result.studies


@step(cat("the HITL overrides {path:string} are written after the eda stage finished"))
def _hitl_after_eda(project: Project, path: str) -> None:
    assert project.runs and all(project.manifest_of(a)["stages"]["eda"]["status"] == "completed" for a in project.runs)
    _write_hitl(project, (ROOT / s(path)).read_text(encoding="utf-8"))


@step(cat("the HITL overrides {path:string}"))
def _hitl_fixture(project: Project, path: str) -> None:
    _write_hitl(project, (ROOT / s(path)).read_text(encoding="utf-8"))


@step(cat("the HITL overrides set {key:string} to {value:value}"))
def _hitl_value(project: Project, key: str, value: str) -> None:
    _hitl_set(project, s(key), lit(value))


@step(cat("the HITL overrides (?P<what>disable every candidate|exclude every feature from training)"))
def _hitl_bulk(project: Project, what: str) -> None:
    if what == "disable every candidate":
        for c in project.cfg["modeling"]["candidates"]:
            _hitl_set(project, f"modeling.candidates[{c['name']}].enabled", False)
        return
    names = [v["name"] for v in project.cfg["variables"] if v["dependency"] == "independent"]
    names += [d["name"] for d in project.cfg["feature_engineering"].get("derived_features", [])]
    for name in names:
        _hitl_set(project, f"variables[{name}].exclude_from_training", True)


@step(cat("the training report has an HITL Overrides table with {n:int} rows"))
def _hitl_table(project: Project, n: str) -> None:
    assert len(_hitl_rows(project)) == int(n), _hitl_rows(project)


@step(cat("the row for {key:string} shows before {before:string} and after {after:string}"))
def _hitl_row(project: Project, key: str, before: str, after: str) -> None:
    from ml_cycle.adapters.outbound.reports import escape

    assert [escape(s(key)), escape(s(before)), escape(s(after))] in _hitl_rows(project), _hitl_rows(project)


@step(cat("the manifest of {alias:string} records the overrides SHA-256 and the same {n:int} changes"))
def _hitl_manifest(project: Project, alias: str, n: str) -> None:
    from ml_cycle.adapters.outbound.reports import escape

    hitl = project.manifest_of(s(alias))["hitl"]
    assert hitl["overrides_sha256"] == _sha(project.hitl_file)
    assert len(hitl["applied"]) == int(n)
    assert [escape(c["key"]) for c in hitl["applied"]] == [row[0] for row in _hitl_rows(project)]


@step(cat("{name:string} was trained with base estimators {names:list}"))
def _base_estimators(project: Project, name: str, names: str) -> None:
    cv = _cv(project)
    params = json.loads(cv.loc[cv["model_name"] == s(name), "params_json"].iloc[0])
    bases = sorted(k for k in params if k not in ("meta_estimator", "weights"))  # params_json keys are sorted
    assert bases == sorted(lit(names)), params


@step(cat("the champion is the baseline with role {role:string}"))
def _baseline_champion(project: Project, role: str) -> None:
    promotion = project.manifest()["promotion"]
    assert promotion["champion"] == project.cfg["modeling"]["baseline"]["name"], promotion
    assert [a["role"] for a in _train_artifacts(project, "model_bundle")] == [s(role)]


# ---------------------------------------------------------------- run lifecycle and CLI with eda
@step(cat("the train stage read the train partition listed in the manifest of {alias:string}"))
def _read_listed(project: Project, alias: str) -> None:
    (train,) = [a for a in project.manifest_of(s(alias))["stages"]["validate"]["artifacts"] if a["kind"] == "train_split"]
    assert str(Path(train["path"]).resolve()) in project.reads


@step(cat("every training artifact is prefixed with the run_id of {alias:string}"))
def _prefixed(project: Project, alias: str) -> None:
    manifest = project.manifest_of(s(alias))
    artifacts = manifest["stages"]["train"]["artifacts"]
    assert artifacts and all(Path(a["path"]).name.startswith(manifest["run_id"] + "-") for a in artifacts)


@step(cat("the validate stage completes successfully"))
def _validate_ok(project: Project) -> None:
    assert project.manifest()["stages"]["validate"]["status"] == "completed"


@step(cat("the eda stage generates yyyy-mm-dd-HHMMSS-eda-report.md"))
def _eda_named(project: Project) -> None:
    manifest = project.manifest()
    assert manifest["stages"]["eda"]["status"] == "completed"
    (report,) = _eda_artifacts(project, "eda_report", manifest)
    name = Path(report["path"]).name
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}-\d{6}-eda-report\.md", name) and name.startswith(manifest["run_id"])
    assert Path(report["path"]).is_file()


@step(cat("the pipeline halts without entering the train stage"))
def _no_train(project: Project) -> None:
    assert "train" not in project.manifest()["stages"]
