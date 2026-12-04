# Contributing Guidelines (Spec-Driven Development)

This repository enforces **Spec-Driven Development (SDD)**. Formal specifications inside `specs/` are the single source of truth for behavior, interfaces, data models, security policies, and observability.

## The Golden Rule
> **No implementation code is written or merged without first authoring or updating the corresponding specification in `specs/`.**

## Pull Request Lifecycle

1. **Propose & Specify (`specs/`)**:
   - Open a **Spec Change** issue using `.github/ISSUE_TEMPLATE/spec-change.yml`.
   - Author or update the relevant PRDs, ADRs, API contracts, data schemas, UI tokens, security policies, or Gherkin `.feature` files in `specs/`.
2. **Lint & Validate (`tools/linters/`)**:
   - Run `make spec-lint` and `make spec-diff` to enforce style rules and prevent unintended breaking changes.
   - Run `make lint`, `make typecheck`, `make architecture` and `make coverage` before pushing; CI also runs `make audit`. After changing dependencies in `pyproject.toml`, run `make lock` and commit `constraints.txt`. Pull requests run the acceptance scenarios their change can affect (`make test-acceptance-affected`); the full suite runs nightly, and a failure there opens an issue. Pull requests must not weaken tests or gates (`make test-guard`); when a weakening is justified, explain it in the pull request and the maintainer adds the `allow-test-weakening` label. To run ruff, spec-lint and codegen on every commit, run `pre-commit install` once (configured in `.pre-commit-config.yaml`).
3. **Generate Artifacts (`src/ml_cycle/generated/` & `docs/rendered/`)**:
   - Run `make codegen` to compile specs into typed DTOs, clients, server stubs, mocks, and static docs.
   - **Never manually edit files inside `src/ml_cycle/generated/` or `docs/rendered/`.**
4. **Write Failing Tests First (Red)**:
   - Implement contract tests (`tests/contract/`), acceptance tests (`tests/acceptance/`), integration tests (`tests/integration/`), and unit tests (`tests/unit/`).
5. **Implement Domain & Adapters (Green)**:
   - Write pure domain logic in `src/ml_cycle/core/` and infrastructure adapters in `src/ml_cycle/adapters/` until all verification suites pass (`make test-all`).
