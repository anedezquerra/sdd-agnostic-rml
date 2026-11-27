# ADR 004: Single `ml_cycle` Package with Hexagonal Sub-packages

## Status
Accepted

## Context
The specification requires the entry point `python -m ml_cycle.cli`, but the scaffold placed hexagonal folders (`core/`, `adapters/`, `generated/`, `shared/`) directly under `src/` with no importable package. `src/core/use-cases/` was also not a valid Python identifier.

## Decision
All code lives in one installable package, `src/ml_cycle/`, keeping the hexagonal split inside it:

```
src/ml_cycle/
├── cli.py                 # thin shim: parses args, calls adapters.inbound.cli
├── core/
│   ├── domain/            # Variable, PipelineConfig semantics, LeakageAudit, PromotionDecision ...
│   ├── ports/             # DatasetReader, ArtifactStore, ManifestRepository, ChartRenderer, ModelRegistry ...
│   └── use_cases/         # ValidateRun, RunEda, TrainModels, EvaluateModels, Predict
├── adapters/
│   ├── inbound/           # CLI adapter
│   └── outbound/          # pandas/pyarrow readers, joblib store, matplotlib/seaborn renderer, filesystem manifest store
├── generated/             # DO NOT EDIT: Pydantic models generated from specs/data/schemas/ (ADR-003)
└── shared/
    ├── config/            # loads YAML (safe loader), applies generated models + semantic validators
    ├── errors/            # PipelineError hierarchy carrying error-policy codes
    └── telemetry/         # structured daily log
```

Rules:
* `core/` imports nothing from `adapters/` and no I/O or plotting libraries; numerical libraries (numpy, pandas, scikit-learn) are allowed because they are the domain's vocabulary.
* `adapters/` implement `core/ports/`.
* `cli.py` exists only to satisfy the `python -m ml_cycle.cli` contract.

## Consequences
* The CLI contract and the folder structure agree; `pip install -e .` exposes `ml_cycle`.
* Generated code moves from `src/generated/` to `src/ml_cycle/generated/`; `.gitattributes`, `.gitignore`, `pyproject.toml` and the drift check reference the new path.
* `make architecture` (import-linter, configured in `pyproject.toml`) enforces that `core` and `shared` never import `adapters` and that `core` imports no plotting library; CI runs it.
