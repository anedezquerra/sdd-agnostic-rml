"""The binary task (spec §3.1, FR-TSK-01…04): labels, class checks, probabilities, class weights and ensembles."""

from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_cycle.core.domain.config_rules import config_semantics
from ml_cycle.core.domain.estimators import load_registry, make_estimator
from ml_cycle.core.domain.ingestion import ingest
from ml_cycle.core.domain.partitioning import CV_FOLD, fold_training_rows, partition
from ml_cycle.core.domain.task import REGRESSION, task_for
from ml_cycle.shared.config.loader import load_config
from ml_cycle.shared.errors import Notices, PipelineError

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "tests/fixtures/valid/pipeline_config_binary.yaml"
CLASSIFIERS = sorted(name for name, row in load_registry(ROOT).items() if "binary" in row["tasks"].split("|"))


def cfg_with(target: dict[str, Any], **partitioning: Any) -> dict[str, Any]:
    part = {"test_size": 0.2, "validation_size": 0.2, "split_strategy": "stratified", "temporal_column": "when",
            "cv_strategy": {"enabled": True, "method": "stratified_kfold", "n_splits": 5}, **partitioning}
    return {"project": {"task_type": "binary", "random_state": 42}, "partitioning": part,
            "ingestion": {"missing_sentinels": [""]},
            "variables": [{"name": "label", "dependency": "dependent", **target}]}


CATEGORICAL = {"type": "categorical", "categories": ["pass", "fail"], "positive_class": "fail"}
BOOLEAN = {"type": "boolean"}
TASK = task_for(cfg_with(CATEGORICAL))


def ingested(values: list[Any], target: dict[str, Any]) -> tuple[pd.Series, Notices]:
    notices = Notices()
    frame, _ = ingest(pd.DataFrame({"label": pd.Series(values, dtype=object)}),
                      {**cfg_with({**target, "acquisition_time": "after_target"}), "ingestion": {
                          "missing_sentinels": [""], "drop_exact_duplicates": False}}, notices)
    return frame["label"], notices


# ---------------------------------------------------------------- labels
def test_the_positive_class_is_one_whatever_its_place_in_the_class_order() -> None:
    labels, _ = ingested(["fail", "pass", "fail", "pass"], CATEGORICAL)
    assert TASK.target_values(labels).tolist() == [1, 0, 1, 0]
    first = task_for(cfg_with({**CATEGORICAL, "categories": ["fail", "pass"]}))
    assert first.target_values(labels).tolist() == [1, 0, 1, 0]


def test_a_boolean_target_has_true_as_positive_class() -> None:
    task = task_for(cfg_with(BOOLEAN))
    labels, _ = ingested(["yes", "0", "True", "n"], BOOLEAN)
    assert task.target_values(labels).tolist() == [1, 0, 1, 0]
    assert task.target_metadata(labels) == {"task_type": "binary", "classes": ["false", "true"], "positive_class": "true",
                                            "class_counts": {"false": 2, "true": 2}}


def test_numeric_labels_compare_as_text() -> None:
    target = {"type": "categorical", "positive_class": 1}
    labels, _ = ingested(["0", "1", "1"], target)
    task = task_for(cfg_with(target))
    assert task.target_values(labels).tolist() == [0, 1, 1]
    assert task.target_metadata(labels)["classes"] == ["0", "1"]


def test_metadata_keeps_the_declared_class_order() -> None:
    labels, _ = ingested(["fail", "pass", "pass"], CATEGORICAL)
    assert TASK.target_metadata(labels) == {"task_type": "binary", "classes": ["pass", "fail"], "positive_class": "fail",
                                            "class_counts": {"pass": 2, "fail": 1}}


@pytest.mark.parametrize(("target", "values", "code", "named"), [
    (CATEGORICAL, ["pass", "fail", "rework", "rework"], "E-ING-014", "rework"),
    (BOOLEAN, ["true", "false", "maybe"], "E-ING-014", "maybe"),
    ({"type": "categorical", "positive_class": "fail"}, ["pass", "fail", "rework"], "E-ING-015", "rework"),
    ({"type": "categorical", "positive_class": "broken"}, ["pass", "fail"], "E-ING-015", "broken"),
    (CATEGORICAL, ["pass", "pass"], "E-ING-009", "pass"),
])
def test_unusable_labels_stop_the_run(target: dict[str, Any], values: list[str], code: str, named: str) -> None:
    with pytest.raises(PipelineError) as error:
        ingested(values, target)
    assert error.value.code == code and named in str(error.value)


def test_missing_labels_are_dropped_not_refused() -> None:
    labels, notices = ingested(["pass", "", "fail"], CATEGORICAL)
    assert len(labels) == 2 and "W-ING-004" in notices.codes()


# ---------------------------------------------------------------- partitions and class presence
def labelled(n: int, positives: list[int]) -> pd.DataFrame:
    label = np.where(np.isin(np.arange(n), positives), "fail", "pass")
    return pd.DataFrame({"row_id": np.arange(n), "label": pd.Categorical(label, categories=["pass", "fail"]),
                         "when": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n), unit="h")})


def test_stratified_partitions_keep_the_class_shares() -> None:
    parts = partition(labelled(200, list(range(0, 200, 5))), cfg_with(CATEGORICAL), Notices())
    assert (parts.test["label"] == "fail").sum() == 8
    assert parts.train.groupby(CV_FOLD)["label"].apply(lambda x: (x == "fail").sum()).between(6, 7).all()


@pytest.mark.parametrize("cv_enabled", [True, False])
def test_a_class_too_small_to_stratify_is_named(cv_enabled: bool) -> None:
    cfg = cfg_with(CATEGORICAL, cv_strategy={"enabled": cv_enabled, "method": "stratified_kfold", "n_splits": 5})
    with pytest.raises(PipelineError) as error:
        partition(labelled(100, [3]), cfg, Notices())
    assert error.value.code == "E-PRT-002" and "fail" in str(error.value) and "1" in str(error.value)


def test_a_class_missing_from_the_first_time_ordered_training_rows_stops_the_run() -> None:
    cfg = cfg_with(CATEGORICAL, split_strategy="temporal", cv_strategy={"enabled": True, "method": "time_series_split",
                                                                       "n_splits": 5})
    partition(labelled(120, [2, 40, 60, 110]), cfg, Notices())  # fold 0 trains on rows 0-15 and row 2 is there
    with pytest.raises(PipelineError) as error:
        partition(labelled(120, [40, 60, 110]), cfg, Notices())
    assert error.value.code == "E-PRT-002" and "fold 0" in str(error.value)


def test_a_rare_class_can_be_stratified_without_a_library_warning() -> None:
    """Three positive rows for five folds: every fold still trains on two of them or more."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parts = partition(labelled(100, [1, 2, 3, 4]), cfg_with(CATEGORICAL), Notices())
    assert (parts.train["label"] == "fail").sum() == 3


def test_too_few_rows_for_the_folds_or_the_held_out_side_is_e_prt_001() -> None:
    with pytest.raises(PipelineError) as folds:
        partition(labelled(8, [0, 1, 2, 3]), cfg_with(CATEGORICAL), Notices())  # 3 rows per class, 5 folds
    with pytest.raises(PipelineError) as held:
        partition(labelled(8, [0, 1, 2, 3]), cfg_with(CATEGORICAL, test_size=0.05), Notices())  # 1 Test row, 2 classes
    assert folds.value.code == held.value.code == "E-PRT-001"


def test_training_rows_of_a_fold_expand_only_with_time_ordered_folds() -> None:
    folds = pd.Series([-1, 0, 1, 2])
    assert fold_training_rows(folds, 1, "time_series_split").tolist() == [True, True, False, False]
    assert fold_training_rows(folds, 1, "kfold").tolist() == [True, True, False, True]


# ---------------------------------------------------------------- probabilities, weights and the naive reference
def test_balanced_weights_give_both_classes_the_same_total() -> None:
    y = np.array([1, 0, 0, 0])
    assert TASK.training_weights(y, None, "none") is None
    assert TASK.training_weights(y, None, "balanced").tolist() == [2.0, 2 / 3, 2 / 3, 2 / 3]
    declared = np.array([1.0, 3.0, 1.0, 1.0])
    assert TASK.training_weights(y, declared, "none") is declared
    assert TASK.training_weights(y, declared, "balanced").tolist() == [2.0, 2.0, 2 / 3, 2 / 3]
    assert REGRESSION.training_weights(y, declared, "none") is declared


def test_the_naive_reference_is_the_weighted_share_of_positives() -> None:
    y, w = np.array([1, 0, 0, 0]), np.array([3.0, 1.0, 1.0, 1.0])
    strategy = TASK.naive_strategy("pr_auc")
    assert strategy == "class_shares"
    assert TASK.naive_prediction(strategy, y, None, 2).tolist() == [0.25, 0.25]
    assert TASK.naive_prediction(strategy, y, w, 1).tolist() == [0.5]


def test_plugins_get_labels_at_one_half() -> None:
    assert TASK.plugin_values(np.array([0.49, 0.5, 0.9])).tolist() == [0.0, 1.0, 1.0]
    assert REGRESSION.plugin_values(np.array([0.49, 7.0])).tolist() == [0.49, 7.0]


def test_the_report_warns_about_probabilities_only_when_classes_are_weighted() -> None:
    metadata = {"classes": ["pass", "fail"], "positive_class": "fail", "class_counts": {"pass": 3, "fail": 1}}
    rows, sentence = TASK.report_rows(metadata, "none")
    assert dict(rows)["Positive class"] == "fail" and sentence is None
    assert "probabilities" in (TASK.report_rows(metadata, "balanced")[1] or "")
    assert REGRESSION.report_rows({"target_range": {}}, "none") == ([], None)


FAST = {"LogisticRegression": {"max_iter": 500}, "KNeighborsClassifier": {"n_neighbors": 9}, "GaussianNB": {},
        "DecisionTreeClassifier": {"max_depth": 4}, "CatBoostClassifier": {"iterations": 20},
        "HistGradientBoostingClassifier": {"max_iter": 20}}


@pytest.fixture(scope="module")
def sample() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
    return X, (X["a"] + X["b"] + rng.normal(scale=0.5, size=300) > 0.7).to_numpy().astype(int)


@pytest.mark.parametrize("name", CLASSIFIERS)
def test_every_registered_classifier_works_alone_and_in_ensembles(name: str, sample: tuple[pd.DataFrame, np.ndarray]) -> None:
    X, y = sample
    registry = load_registry(ROOT)
    params = FAST.get(name, {"n_estimators": 20})
    bases = [("one", make_estimator(registry, name, params, 1)),
             ("two", make_estimator(registry, "LogisticRegression", {}, 1))]
    models = [make_estimator(registry, name, params, 1), TASK.voting(bases, [2.0, 1.0]),
              TASK.stacking(bases, make_estimator(registry, "LogisticRegression", {}, 1), False, 1)]
    weights = {"sample_weight": TASK.training_weights(y, None, "balanced")} if registry[name]["sample_weight"] == "true" else {}
    for model in models:
        p = TASK.predict(TASK.wrap(model, "none").fit(X, y, **weights), X)
        assert p.shape == (300,) and ((p >= 0) & (p <= 1)).all()
        assert p[y == 1].mean() > p[y == 0].mean() + 0.2


# ---------------------------------------------------------------- configuration rules (FR-TSK-01, FR-TSK-02)
@pytest.fixture(scope="module")
def binary_cfg() -> dict[str, Any]:
    return load_config(CONFIG).cfg


def findings(cfg: dict[str, Any]) -> list[str]:
    return [f.split(":")[0] for f in config_semantics(cfg, CONFIG.parent, ROOT) if f[:2] in ("E-", "W-") and "LEAK" not in f
            and "W-PRT-003" not in f]


def changed(cfg: dict[str, Any], **target: Any) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    variable = out["variables"][-1]
    for key, value in target.items():
        variable.pop(key, None)
        if value is not None:
            variable[key] = value
    return out


def test_the_reference_binary_configuration_is_clean(binary_cfg: dict[str, Any]) -> None:
    assert findings(binary_cfg) == []


@pytest.mark.parametrize(("target", "codes"), [
    ({"categories": None}, []),
    ({"type": "boolean", "categories": None, "positive_class": None}, []),
    ({"type": "boolean", "categories": None}, ["E-CFG-021"]),
    ({"type": "numerical", "categories": None, "positive_class": None}, ["E-CFG-012"]),
    ({"type": "ordinal", "positive_class": None}, ["E-CFG-012"]),
    ({"type": "string", "categories": None, "positive_class": None}, ["E-CFG-012"]),
    ({"positive_class": None}, ["E-CFG-021"]),
    ({"positive_class": "broken"}, ["E-CFG-021"]),
    ({"categories": ["pass", "fail", "rework"]}, ["E-CFG-021"]),
    ({"target_transform": "log1p"}, ["E-CFG-012"]),
    ({"target_transform": "none"}, []),
])
def test_target_declarations(binary_cfg: dict[str, Any], target: dict[str, Any], codes: list[str]) -> None:
    assert findings(changed(binary_cfg, **target)) == codes


def test_a_positive_class_belongs_to_the_target_only(binary_cfg: dict[str, Any]) -> None:
    cfg = copy.deepcopy(binary_cfg)
    next(v for v in cfg["variables"] if v["name"] == "region_code")["positive_class"] = "R1"
    assert findings(cfg) == ["E-CFG-012"]


def test_split_metric_and_estimator_must_fit_the_task(binary_cfg: dict[str, Any]) -> None:
    cfg = copy.deepcopy(binary_cfg)
    cfg["partitioning"]["split_strategy"] = "stratified_binned"  # one finding, not a second one from the split/CV table
    assert findings(cfg) == ["E-CFG-021"]
    cfg = copy.deepcopy(binary_cfg)
    cfg["modeling"]["tie_breaker_metric"] = "rmse"
    cfg["evaluation"]["builtin_metrics"].append("mae")
    cfg["modeling"]["baseline"] = {"name": "b", "estimator": "Ridge"}
    assert findings(cfg) == ["E-CFG-021"] * 3


def test_accuracy_and_unweightable_estimators(binary_cfg: dict[str, Any]) -> None:
    cfg = copy.deepcopy(binary_cfg)
    cfg["modeling"]["primary_metric"] = "accuracy"
    assert findings(cfg) == ["W-CFG-003"]
    cfg = copy.deepcopy(binary_cfg)
    cfg["modeling"]["candidates"][0].update(estimator="KNeighborsClassifier", params={})
    assert findings(cfg) == []
    cfg["modeling"]["class_weight"] = "balanced"
    assert findings(cfg) == ["E-CFG-018"]


def test_classification_settings_do_not_fit_regression() -> None:
    cfg = load_config(ROOT / "tests/fixtures/valid/pipeline_config.yaml").cfg
    assert findings(cfg) == ["W-PRT-002"] and cfg["project"]["task_type"] == "regression"
    for kind in ("categorical", "boolean", "ordinal", "string"):
        other = copy.deepcopy(cfg)
        next(v for v in other["variables"] if v["dependency"] == "dependent")["type"] = kind
        assert "E-CFG-012" in findings(other), kind
    cfg["modeling"]["class_weight"] = "balanced"
    cfg["modeling"]["tie_breaker_metric"] = "roc_auc"
    cfg["partitioning"]["split_strategy"] = "stratified"
    assert sorted(findings(cfg)) == ["E-CFG-021"] * 3 + ["W-PRT-002"]
