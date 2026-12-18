"""Capture what the engine produces for regression, and compare two captures exactly (ADR-010).

A change that must not alter regression results is proved by running the same cases with the old and the new
engine on the same machine. Numbers are compared at full precision, so a capture is not portable between
machines or library versions and is never committed.

Usage:
    git worktree add ../reference origin/main
    python tools/scripts/regression_reference.py capture before.json --source ../reference/src
    python tools/scripts/regression_reference.py capture after.json
    python tools/scripts/regression_reference.py compare before.json after.json

Every case is a full run (validate, eda, train, evaluate, predict). Together the cases cover each split
strategy, each target transform, CV and a validation set, tuning, sample weights, every ensemble type,
target encoding, SHAP, each outlier action and the target warnings. Captured: exit codes, notices, the
promotion, every Parquet artifact, the reports, bundle metadata, the inference audit and figure hashes.
Two EDA plots with unseeded randomness are only checked for existence. Run identifiers, timestamps, paths and the hashes that depend on them are masked.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from ruamel.yaml import YAML

from ml_cycle.adapters.outbound.bundles import load_bundle

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/valid"
RUN_ID = re.compile(r"\d{4}-\d{2}-\d{2}-\d{6}")
MASKS = [(re.compile(r"\b[0-9a-f]{64}\b"), "<sha256>"), (RUN_ID, "<run>"),
         (re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?= \|)"), "<time>")]
VOLATILE_METADATA = {"run_id", "timestamp", "dataset_sha256"}
VOLATILE_AUDIT = {"run_id", "created_at", "model_bundle", "model_bundle_sha256", "source_run_id", "input_data",
                  "input_sha256"}
TARGET = "target_yield"
UNSEEDED_PLOTS = ("scatter_reg", "boxplot_strip")  # seaborn draws their band and jitter without a seed


def _synthetic() -> Any:
    path = ROOT / "tests/fixtures/generators/synthetic.py"
    spec = importlib.util.spec_from_file_location("synthetic", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------- cases
def _variable(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    return next(v for v in cfg["variables"] if v["name"] == name)


def _small_models(cfg: dict[str, Any]) -> None:
    """Fewer trees, resamples and pixels: the same code paths in a fraction of the time."""
    for candidate in cfg["modeling"]["candidates"]:
        if "n_estimators" in candidate.get("params", {}):
            candidate["params"]["n_estimators"] = 40
        if "n_jobs" in candidate.get("params", {}):
            candidate["params"]["n_jobs"] = 1  # threads add up tree predictions in any order: last digits vary
    cfg["hyperparameter_tuning"]["enabled"] = False
    cfg["evaluation"]["bootstrap"]["n_resamples"] = 100
    cfg["visual_eda"]["layout"]["dpi"] = 50


def reference(cfg: dict[str, Any], frame: pd.DataFrame) -> None:
    """Stratified CV, yeo-johnson, stacking: the reference configuration."""


def holdout(cfg: dict[str, Any], frame: pd.DataFrame) -> None:
    """Validation set, log1p, tuning, weights, voting, target encoding, SHAP skipped, outliers dropped."""
    cfg["partitioning"]["cv_strategy"]["enabled"] = False
    _variable(cfg, TARGET)["target_transform"] = "log1p"
    _variable(cfg, "region_code")["encoding"] = "target"
    cfg["variables"].append({"name": "row_weight", "type": "sample_weight", "dependency": "metadata",
                             "acquisition_time": "long_before_target"})
    frame["row_weight"] = [1.0 + i % 3 for i in range(len(frame))]
    cfg["analytic_eda"]["outlier_detection"]["training_action"] = "drop_from_train"
    cfg["modeling"].update(primary_metric="mae", tie_breaker_metric="rmse", min_baseline_lift_pct=0.0)
    cfg["modeling"]["candidates"] = [c for c in cfg["modeling"]["candidates"] if c["name"] != "stacked_ensemble"]
    cfg["modeling"]["candidates"].append({"name": "vote", "enabled": True, "type": "voting",
                                          "base_estimators": ["random_forest", "lightgbm_reg"], "weights": [1.0, 2.0]})
    tuning = cfg["hyperparameter_tuning"]
    tuning.update(enabled=True, n_trials=3)
    tuning["search_spaces"] = {"lightgbm_reg": {"num_leaves": {"type": "int", "low": 7, "high": 31}}}
    cfg["evaluation"]["residual_diagnostics"]["compute_shap"] = True


def temporal(cfg: dict[str, Any], frame: pd.DataFrame) -> None:
    """Time-ordered folds, no transform, a custom primary metric, every candidate saved, winsorizing."""
    cfg["partitioning"]["split_strategy"] = "temporal"
    cfg["partitioning"]["cv_strategy"].update(method="time_series_split", n_splits=3)
    _variable(cfg, TARGET)["target_transform"] = "none"
    cfg["analytic_eda"]["outlier_detection"]["training_action"] = "winsorize"
    cfg["modeling"].update(primary_metric="custom:business_asymmetric_loss", save_all_candidates=True)


def grouped(cfg: dict[str, Any], frame: pd.DataFrame) -> None:
    """Grouped folds, box-cox, frequency encoding."""
    cfg["partitioning"]["split_strategy"] = "group"
    cfg["partitioning"]["cv_strategy"].update(method="group_kfold", n_splits=3)
    _variable(cfg, TARGET)["target_transform"] = "box-cox"
    _variable(cfg, "region_code")["encoding"] = "frequency"


def few_values(cfg: dict[str, Any], frame: pd.DataFrame) -> None:
    """A target with two values, one of them rare: W-ING-007, stratification falls back (W-PRT-004), SHAP."""
    frame[TARGET] = [2000.0 if i % 60 == 0 else 1000.0 for i in range(len(frame))]
    _variable(cfg, TARGET)["target_transform"] = "none"
    cfg["evaluation"]["residual_diagnostics"]["compute_shap"] = True  # LightGBM wins here


CASES: dict[str, Callable[[dict[str, Any], pd.DataFrame], None]] = {
    f.__name__: f for f in (reference, holdout, temporal, grouped, few_values)}


# ---------------------------------------------------------------------- capture
def _masked(text: str) -> str:
    for pattern, replacement in MASKS:
        text = pattern.sub(replacement, text)
    return text


def _frame(path: Path) -> str:
    """A Parquet file as text: column types, then every value at full precision."""
    frame = pd.read_parquet(path).drop(columns=["run_id", "source_run_id"], errors="ignore")
    types = ", ".join(f"{c}:{t}" for c, t in frame.dtypes.items())
    return types + "\n" + str(frame.to_csv(index=False))


def _notices(findings: list[Any]) -> list[str]:
    return [_masked(json.dumps(f, sort_keys=True, default=str)) for f in findings]


def _collect(project: Path, bundles: list[Path]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for folder in ("temp", "reports", "figures"):
        for path in sorted((project / "artifacts" / folder).iterdir()):
            name = f"{folder}/{RUN_ID.sub('', path.name).lstrip('-')}"
            if path.suffix == ".parquet":
                out[name] = _frame(path)
            elif path.suffix == ".md":
                out[name] = _masked(path.read_text(encoding="utf-8"))
            else:
                unseeded = path.stem.split("-", 4)[-1].startswith(UNSEEDED_PLOTS)
                out[name] = "drawn" if unseeded else hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted((project / "artifacts/manifests").glob("*-run-manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        kind = manifest.get("kind", "training")
        out[f"manifest/{kind}/promotion"] = manifest.get("promotion")
        for stage, entry in manifest["stages"].items():
            out[f"manifest/{kind}/{stage}"] = {
                "status": entry["status"], "errors": _notices(entry.get("errors", [])),
                "warnings": _notices(entry.get("warnings", [])),
                "artifacts": [[a["kind"], a.get("role")] for a in entry.get("artifacts", [])]}
    for path in bundles:
        bundle, _ = load_bundle(path)  # the current engine, also for bundles the reference engine wrote
        name = RUN_ID.sub("", path.name).lstrip("-")
        out[f"bundle/{name}"] = {
            "schema_version": bundle["schema_version"], "input_schema": bundle["input_schema"],
            "steps": [type(step).__name__ for _, step in bundle["pipeline"].steps],
            "metadata": {k: v for k, v in bundle["metadata"].items() if k not in VOLATILE_METADATA}}
    for path in (project / "logs").glob("*-inference-audit.json"):
        audit = json.loads(path.read_text(encoding="utf-8"))
        out["audit"] = {k: v for k, v in audit.items() if k not in VOLATILE_AUDIT}
    return dict(json.loads(json.dumps(out, default=str), parse_constant=str))  # "NaN" equals itself


def run_case(name: str, project: Path, env: dict[str, str]) -> dict[str, Any]:
    synthetic = _synthetic()
    yaml = YAML(typ="safe")
    cfg = yaml.load((FIXTURES / "pipeline_config.yaml").read_text(encoding="utf-8"))
    frame = synthetic.make_synthetic_regression(n_rows=600, defects={"missing": {"sensor_temp_c": 4}})
    _small_models(cfg)
    CASES[name](cfg, frame)
    shutil.copytree(FIXTURES / "plugins", project / "plugins")
    synthetic.write_dataset(frame, project / "data/raw/dataset.csv")
    synthetic.write_dataset(synthetic.make_inference_frame(), project / "data/inference/new_batch.csv")
    with (project / "pipeline_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.dump(cfg, handle)

    def cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-m", "ml_cycle.cli", "--config", "pipeline_config.yaml", *args],
                              cwd=project, env=env, capture_output=True, encoding="utf-8", errors="replace")

    trained = cli("--stage", "all")
    if trained.returncode:
        raise SystemExit(f"case {name} did not train (exit {trained.returncode}):\n{trained.stderr[-3000:]}")
    bundles = sorted((project / "artifacts/models").glob("*.pkl"))
    (manifest,) = (project / "artifacts/manifests").glob("*-run-manifest.json")
    champion = next(a["path"] for a in json.loads(manifest.read_text(encoding="utf-8"))["stages"]["train"]["artifacts"]
                    if a.get("role") in ("champion", "baseline_champion"))
    predicted = cli("--stage", "predict", "--model", champion, "--input", "data/inference/new_batch.csv")
    if predicted.returncode:
        raise SystemExit(f"case {name} did not predict (exit {predicted.returncode}):\n{predicted.stderr[-3000:]}")
    return _collect(project, bundles)


def capture(target: Path, source: Path, names: list[str]) -> None:
    env = {**os.environ, "PYTHONPATH": str(source.resolve()), "PYTHONIOENCODING": "utf-8"}
    located = subprocess.run([sys.executable, "-c", "import ml_cycle; print(ml_cycle.__file__)"], env=env,
                             capture_output=True, text=True, check=True).stdout.strip()
    if not Path(located).resolve().is_relative_to(source.resolve()):
        raise SystemExit(f"the engine would be imported from {located}, not from {source}")
    results = {}
    for name in names:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            results[name] = run_case(name, Path(folder), env)
        print(f"[reference] {name}: {len(results[name])} items captured")
    target.write_text(json.dumps(results, indent=1, sort_keys=True), encoding="utf-8")


# ---------------------------------------------------------------------- compare
def differences(before: Any, after: Any, where: str = "") -> list[str]:
    """Where two captures differ, one line each; empty when they are identical."""
    if isinstance(before, dict) and isinstance(after, dict):
        out = [f"{where}/{k}: only in the {'first' if k in before else 'second'} capture"
               for k in sorted(before.keys() ^ after.keys())]
        for key in sorted(before.keys() & after.keys()):
            out += differences(before[key], after[key], f"{where}/{key}")
        return out
    if before == after:
        return []
    if isinstance(before, str) and isinstance(after, str) and "\n" in before:
        old, new = before.splitlines(), after.splitlines()
        for number, (a, b) in enumerate(zip(old, new, strict=False), start=1):
            if a != b:
                return [f"{where} line {number}: {a[:160]!r} != {b[:160]!r}"]
        return [f"{where}: {len(old)} lines != {len(new)} lines"]
    return [f"{where}: {str(before)[:160]} != {str(after)[:160]}"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    cap = commands.add_parser("capture", help="run every case and write the results to a JSON file")
    cap.add_argument("target", type=Path)
    cap.add_argument("--source", type=Path, default=ROOT / "src", help="the src/ folder of the engine to run")
    cap.add_argument("--case", action="append", choices=sorted(CASES), help="only this case; may be repeated")
    cmp = commands.add_parser("compare", help="exit 1 and list the differences between two captures")
    cmp.add_argument("before", type=Path)
    cmp.add_argument("after", type=Path)
    args = parser.parse_args(argv)
    if args.command == "capture":
        capture(args.target, args.source, args.case or list(CASES))
        return 0
    before, after = (json.loads(p.read_text(encoding="utf-8")) for p in (args.before, args.after))
    found = differences(before, after)
    print("\n".join(found[:60]) if found else f"[reference] identical: {', '.join(sorted(before))}")
    return 1 if found else 0


if __name__ == "__main__":
    with contextlib.suppress(BrokenPipeError):
        sys.exit(main())
