.PHONY: help install lock check coverage test-guard test-e2e fixtures intake-template lint typecheck architecture audit spec-lint spec-diff codegen verify-drift test-unit test-integration test-contract test-security test-acceptance test-acceptance-affected test-all docs-build mutation

PYTHON ?= python
# Parallel pytest workers for the acceptance suite (pytest-xdist); each train scenario is a full train run.
PYTEST_WORKERS ?= auto

help: ## Show available Spec-Driven Development commands
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install the engine and dev tools at the versions pinned in constraints.txt
	$(PYTHON) -m pip install -c constraints.txt -e ".[dev]"

lock: ## Re-resolve constraints.txt (Python 3.11-3.13, every platform) after changing dependencies in pyproject.toml
	$(PYTHON) -m uv pip compile pyproject.toml --extra dev --universal --python-version 3.11 --custom-compile-command "make lock" -q -o constraints.txt

fixtures: ## Regenerate tests/fixtures/invalid/config/ from the reference configuration
	$(PYTHON) tools/generators/make_invalid_fixtures.py

intake-template: ## Regenerate assets/pipeline_config_intake_template.xlsx from the configuration schema
	$(PYTHON) tools/generators/make_intake_template.py

lint: ## Check style with ruff
	$(PYTHON) -m ruff check .

typecheck: ## Type-check the engine with mypy (configured in pyproject.toml)
	$(PYTHON) -m mypy

architecture: ## Check the package-layout rules of ADR-004 with import-linter (configured in pyproject.toml)
	$(PYTHON) -c "from importlinter.cli import lint_imports_command; lint_imports_command()"

audit: ## Scan the project's resolved runtime dependencies for known vulnerabilities with pip-audit
	$(PYTHON) -m pip_audit .

check: lint typecheck architecture spec-lint test-guard ## The fast gates to run before every commit (the Claude Code Stop hook runs the same ones, without mypy)

test-guard: ## Fail when tests or quality gates are weaker than on BASE_REF (default origin/main)
	$(PYTHON) tools/validators/test_guard.py --base $(BASE_REF)

spec-lint: ## Check schemas, fixtures, decision tables, features, step catalogue, error codes, paths and traceability
	$(PYTHON) tools/validators/validate_specs.py

BASE_REF ?= origin/main

spec-diff: ## Fail on schema changes whose contract version was not bumped (ADR-008); BASE_REF=origin/main
	$(PYTHON) tools/validators/spec_diff.py --base $(BASE_REF)

codegen: ## Copy schemas and decision tables into src/ml_cycle/generated/ and write the contract version (ADR-003)
	$(PYTHON) tools/generators/codegen.py

verify-drift: codegen ## Fail if src/ml_cycle/generated/ or docs/rendered/ differ from what codegen produces (tracked or not)
	@test -z "$$(git status --porcelain -- src/ml_cycle/generated docs/rendered)" || (git status --porcelain -- src/ml_cycle/generated docs/rendered; echo "[SDD] generated files are out of date: run make codegen and commit"; exit 1)

test-unit: ## Run isolated domain and use-case tests (tests/unit)
	$(PYTHON) -m pytest tests/unit -q

test-integration: ## Run adapter and infrastructure integration tests (tests/integration)
	$(PYTHON) -m pytest tests/integration -q

test-contract: ## Verify specs, schemas and fixtures agree (tests/contract)
	$(PYTHON) -m pytest tests/contract -q

test-acceptance: ## Execute Gherkin BDD scenarios from specs/behavior (tests/acceptance); PYTEST_WORKERS=auto
	$(PYTHON) -m pytest tests/acceptance -q -n $(PYTEST_WORKERS)

coverage: ## Run the unit, integration, contract, security and e2e suites with coverage; fails under the floor in pyproject.toml
	$(PYTHON) -m pytest tests/unit tests/integration tests/contract tests/security tests/e2e -q --cov --cov-report=term-missing

test-e2e: ## Run the engine as a separate process and check the built wheel (tests/e2e)
	$(PYTHON) -m pytest tests/e2e -q

test-acceptance-affected: ## Run only the acceptance scenarios a change against BASE_REF can affect (pull requests; nightly runs them all)
	$(PYTHON) tools/ci/affected_acceptance.py --base $(BASE_REF) --args-file .acceptance-selection.txt
	@if [ -s .acceptance-selection.txt ]; then $(PYTHON) -m pytest -q -n $(PYTEST_WORKERS) @.acceptance-selection.txt; else echo "[acceptance] no scenario affected"; fi

mutation: ## Mutation-test core/domain with mutmut (slow); MODULE=profiles limits it to one module
	$(PYTHON) -c "from mutmut.__main__ import cli; cli()" run "ml_cycle.core.domain.$(MODULE)*"
	$(PYTHON) -c "from mutmut.__main__ import cli; cli()" export-cicd-stats

test-security: ## Run the threat-model security tests (tests/security)
	$(PYTHON) -m pytest tests/security -q

test-all: test-unit test-integration test-contract test-security test-acceptance ## Execute all verification suites

docs-build: ## (not yet implemented) Render documentation into docs/rendered/
	@echo "[DOCS] docs-build is not implemented yet."
