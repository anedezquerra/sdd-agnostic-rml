---
name: run-pipeline
description: Run the ml_cycle CLI end to end (validate, eda, train, evaluate, then predict) on the deterministic synthetic dataset in a scratch project, and check the manifests, reports and notices. Use to confirm a change works on a real run in about two minutes instead of waiting hours for the acceptance suite, to reproduce a bug, or to show what the pipeline produces.
---

# Run the pipeline end to end

The reference configuration, its plugins and the synthetic data generator are everything a real run needs. Run in a scratch folder (the session scratchpad, or a temporary directory), never in the repository root: the pipeline writes `artifacts/`, `logs/` and `data/` next to its configuration.

## 1. Build the scratch project
From the repository root, with `P` set to an empty scratch folder:

```
python - "$P" <<'EOF'
import shutil, sys
from pathlib import Path
sys.path.insert(0, "tests/fixtures/generators")
from synthetic import make_inference_frame, make_synthetic_regression, write_dataset
from ruamel.yaml import YAML

p = Path(sys.argv[1])
shutil.copy("tests/fixtures/valid/pipeline_config.yaml", p / "pipeline_config.yaml")
shutil.copytree("tests/fixtures/valid/plugins", p / "plugins", dirs_exist_ok=True)
write_dataset(make_synthetic_regression(), p / "data/raw/dataset.csv")          # 1,000 rows, seed 42
write_dataset(make_inference_frame(), p / "data/inference/new_batch.csv")       # 200 rows, no target

yaml = YAML()
cfg = yaml.load((p / "pipeline_config.yaml").read_text(encoding="utf-8"))
cfg["hyperparameter_tuning"]["enabled"] = False   # 50 Optuna trials per candidate otherwise
yaml.dump(cfg, (p / "pipeline_config.yaml").open("w", encoding="utf-8"))
EOF
```

Edit the copied `pipeline_config.yaml` further to exercise the change (a new key, estimator, plugin or derived feature). `make_synthetic_regression(defects={...})` injects missing values, sentinels, out-of-range and unparseable values; `make_inference_frame(drift={"sensor_temp_c": 3.0})` shifts a column for drift checks (see `specs/data/contracts/synthetic-dataset.md`).

## 2. Train: validate → eda → train → evaluate
```
cd "$P"
python -m ml_cycle.cli --config pipeline_config.yaml --stage all
```
About 75 seconds with tuning off. Exit code 0 means every stage completed; 1 is a coded error; 2 is a CLI usage error. The notices printed (`W-LEAK-001`, `I-LEAK-001`, `W-PRT-002`, `W-PRT-003`) are expected for the reference configuration. Single stages: `--stage validate`, `--stage eda`, `--stage train`; `--stage evaluate --run-id <run_id>` continues a run.

## 3. Predict
The training manifest `artifacts/manifests/<run_id>-run-manifest.json` lists the bundles under `stages.train.artifacts` (kind `model_bundle`, with a `role` such as `champion` or `baseline_champion`); `promotion` says which model won and why. Then:
```
python -m ml_cycle.cli --config pipeline_config.yaml --stage predict --model artifacts/models/<run_id>-<model>.pkl --input data/inference/new_batch.csv
```
It creates its own inference run: predictions in `artifacts/temp/<run_id>-predictions.parquet`, an audit in `logs/<run_id>-inference-audit.json`. `W-PRD-001` (extra columns ignored) and `W-PRD-004` (drift on `event_timestamp`, a later time window) are expected with the synthetic inference frame.

## 4. Check the result
- Manifests: each stage's `status`, `errors` and `warnings`; artifact paths and SHA-256s; `promotion`.
- Reports: `artifacts/reports/<run_id>-eda-report.md`, `-training-report.md`, `-evaluation-report.md` (figures in `artifacts/figures/`).
- Log: `logs/<date>.log`, JSON Lines.
- For a change, compare against a run without it, or run twice and compare the CV metrics (`artifacts/temp/<run_id>-cv-metrics.parquet`) to check determinism.

## 5. Report and clean up
Tell the user the commands, exit codes, run IDs, champion and any unexpected notice. A real run supplements the tests; it does not replace the scenarios. Delete the scratch folder when done unless the user wants to look at it.
