# Repository Structure (Spec-Driven Development)

This repository implements an end-to-end **Spec-Driven Development (SDD)** architecture. Formal specifications inside `specs/` act as the single source of truth—types, server stubs, clients, mocks, tests, security policies, and documentation are generated from and continuously validated against `specs/`.

---

## Root-Level Files

* **`README.md`**: Project overview, quickstart commands, and links to key architectural documents.
* **`STRUCTURE.md`**: This comprehensive directory and governance reference.
* **`FILES.md`**: File-by-file reference explaining every file, its relations and its authority.
* **`CONTRIBUTING.md`**: Enforces the core SDD rule (*"No implementation PR without a corresponding `specs/` update"*).
* **`CHANGELOG.md`**: Semantic version log tracking specification revisions and implementation releases.
* **`LICENSE`**: Repository software license.
* **`Makefile`**: Universal, language-agnostic task runner (`spec-lint`, `spec-diff`, `codegen`, `verify-drift`, `test-all`, `docs-build`).
* **`pyproject.toml`**: Python project metadata, dev dependencies, and pytest/ruff configuration.
* **`.gitignore`**: Ignores OS/IDE files, build outputs, and secrets while explicitly preserving `.gitkeep`, `src/ml_cycle/generated/`, and `docs/rendered/`.
* **`.gitattributes`**: Enforces LF line endings and marks `src/ml_cycle/generated/**` and `docs/rendered/**` as `linguist-generated=true` so GitHub collapses auto-generated diffs in PRs.
* **`.editorconfig`**: Cross-editor indentation, charset, and whitespace rules.

---

## 1. `.github/` — Repository Governance & CI/CD
Automates spec-first enforcement, review routing, and drift detection.

* **`.github/CODEOWNERS`**: Assigns mandatory review ownership over `specs/`, `specs/security/`, and `tools/generators/`.
* **`.github/workflows/`**: CI/CD pipelines (`sdd-ci.yml`) that lint specs, verify zero codegen drift (`git diff --exit-code`), and run multi-layered test suites.
* **`.github/ISSUE_TEMPLATE/`**: Structured YAML intake forms (`spec-change.yml`, `spec-deviation-bug.yml`, `config.yml`) tying every issue to a target specification.
* **`.github/PULL_REQUEST_TEMPLATE/`**: Pull request checklist (`pull_request_template.md`) verifying spec updates, code generation, ADRs, and contract tests.

---

## 2. `specs/` — Specifications (Single Source of Truth)
Every functional, architectural, behavioral, security, and operational requirement lives here before code is written.

### `specs/product/` — Product & Domain Definition
* **`specs/product/prds/`**: Product Requirement Documents defining business goals, scope, and success metrics.
* **`specs/product/user-stories/`**: Granular user stories, personas, and role-based workflows.
* **`specs/product/domain/`**: Ubiquitous language glossaries, domain entity definitions, and bounded context maps.
* **`specs/product/rfcs/`**: Early-stage Requests for Comments (RFCs) for architectural or product proposals prior to formal spec lock.

### `specs/architecture/` — System Design & Cross-Cutting Decisions
* **`specs/architecture/adr/`**: Architecture Decision Records documenting technical choices, context, alternatives, and trade-offs.
* **`specs/architecture/diagrams/`**: Text-based diagrams (C4 models, Mermaid, PlantUML) version-controlled alongside specs.
* **`specs/architecture/nfr/`**: Non-Functional Requirements specifying latency budgets, throughput targets, availability, and scalability limits.
* **`specs/architecture/integrations/`**: Third-party integration boundaries, sequence diagrams, and upstream/downstream dependency contracts.

### `specs/api/` — Synchronous & Asynchronous Interface Contracts
* **`specs/api/rest/`**: OpenAPI 3.1+ specifications for HTTP/REST endpoints.
* **`specs/api/graphql/`**: GraphQL Schema Definition Language (`.graphql` / `.gql`) contracts.
* **`specs/api/grpc/`**: Protocol Buffers (`.proto`) service and RPC definitions.
* **`specs/api/async/`**: AsyncAPI specifications for event streams, message brokers (Kafka/RabbitMQ), WebSockets, and webhooks.

### `specs/data/` — Persistence, Payloads & Data Governance
* **`specs/data/schemas/`**: Canonical entity models, Entity-Relationship Diagrams (ERDs), and declarative SQL DDL schemas.
* **`specs/data/contracts/`**: JSON Schema, Avro, or Protobuf schemas validating event messages and inter-service payloads.
* **`specs/data/migrations/`**: Declarative schema evolution rules and backward-compatible migration specifications.
* **`specs/data/governance/`**: Data classification matrices, PII/PHI tagging, retention policies, and regulatory compliance maps (GDPR/CCPA).

### `specs/ui/` — Design Systems, Flows & Accessibility
* **`specs/ui/tokens/`**: W3C-compliant Design Tokens (JSON) defining colors, typography, spacing, and elevation.
* **`specs/ui/components/`**: UI component prop/event contracts, variant matrices, and visual state specifications.
* **`specs/ui/flows/`**: User journey maps, wireframes, and formal UI statecharts (e.g., XState definitions).
* **`specs/ui/accessibility/`**: WCAG compliance checklists, keyboard navigation specs, and ARIA role contracts.

### `specs/behavior/` — Executable Behavioral Specifications
* **`specs/behavior/features/`**: Gherkin `.feature` files (`Given / When / Then`) driving Behavior-Driven Development (BDD).
* **`specs/behavior/matrices/`**: Decision tables and boundary edge-case matrices for complex business rules.
* **`specs/behavior/state-machines/`**: Formal state transition diagrams and invariants for stateful entities (e.g., order or payment lifecycles).

### `specs/security/` — Security-as-Code & Compliance
* **`specs/security/threat-models/`**: STRIDE / PASTA threat models, attack trees, and mitigation requirements.
* **`specs/security/policies/`**: Declarative RBAC/ABAC authorization models, OPA/Rego policies, or Cedar permission schemas.
* **`specs/security/compliance/`**: Security control mappings for SOC 2, ISO 27001, HIPAA, or PCI-DSS.

### `specs/observability/` — Telemetry-as-Code
* **`specs/observability/metrics/`**: OpenTelemetry metric definitions, naming conventions, and Service Level Indicators (SLIs).
* **`specs/observability/traces/`**: Distributed tracing span contracts, required attributes, and context propagation rules.
* **`specs/observability/logs/`**: Structured logging JSON schemas and redaction rules.
* **`specs/observability/alerts/`**: Alerting thresholds, SLO burn-rate rules, and severity routing specs.

### `specs/infrastructure/` — Environment & Reliability Specifications
* **`specs/infrastructure/topologies/`**: Cloud network topologies, service meshes, and regional deployment specifications.
* **`specs/infrastructure/environments/`**: Configuration parity rules and resource sizing specs across `dev`, `staging`, and `prod`.
* **`specs/infrastructure/slo/`**: Service Level Agreements (SLAs), Service Level Objectives (SLOs), and error budget policies.

### `specs/ai/` — LLM, Prompt & Agentic Specifications
* **`specs/ai/prompts/`**: Versioned prompt templates, system instructions, and structured context assembly specs.
* **`specs/ai/agents/`**: Agent orchestration graphs, tool-use schemas (MCP/OpenAPI tools), and human-in-the-loop escalation rules.
* **`specs/ai/evals/`**: Golden evaluation datasets, scoring rubrics, and minimum accuracy/latency thresholds.
* **`specs/ai/guardrails/`**: Input/output safety filters, PII redaction policies, and deterministic fallback specifications.

---

## 3. `src/` — Application Implementation (Hexagonal Architecture)
Application code is strictly structured so core business rules remain isolated from frameworks and constrained by `specs/`. All code lives in the single installable package `ml_cycle`, with the hexagonal layers as sub-packages (ADR-004, `specs/architecture/adr/004-package-layout.md`).

### `src/ml_cycle/cli.py` — CLI Entry Point
* Thin shim satisfying the `python -m ml_cycle.cli` contract; delegates to `adapters/inbound/`.

### `src/ml_cycle/core/` — Pure Domain & Application Layer (No I/O or Framework Dependencies)
* **`src/ml_cycle/core/domain/`**: Pure domain entities, value objects, aggregates, and domain events.
* **`src/ml_cycle/core/use_cases/`**: Application services, command handlers, and query orchestrators.
* **`src/ml_cycle/core/ports/`**: Inbound and outbound interface definitions (ports) decoupling business logic from I/O.

### `src/ml_cycle/adapters/` — Infrastructure & Transport Adapters
* **`src/ml_cycle/adapters/inbound/`**: Driving adapters translating external requests into core use cases (REST controllers, GraphQL resolvers, gRPC servers, CLI commands, queue consumers).
* **`src/ml_cycle/adapters/outbound/`**: Driven adapters implementing outbound ports (database repositories, event publishers, cache clients, third-party SDK wrappers).

### `src/ml_cycle/generated/` — Auto-Generated Artifacts (**DO NOT EDIT MANUALLY**)
* **`src/ml_cycle/generated/types/`**: Data Transfer Objects (DTOs), enums, and schema types compiled from `specs/api/` and `specs/data/`.
* **`src/ml_cycle/generated/clients/`**: Strongly-typed HTTP, gRPC, and event clients generated from interface specs.
* **`src/ml_cycle/generated/servers/`**: Server router bindings, interface stubs, and runtime request/response schema validators.
* **`src/ml_cycle/generated/mocks/`**: Spec-compliant mock servers and test data factories derived from schemas.

### `src/ml_cycle/shared/` — Cross-Cutting Runtime Utilities
* **`src/ml_cycle/shared/config/`**: Strongly-typed, schema-validated configuration loaders.
* **`src/ml_cycle/shared/telemetry/`**: OpenTelemetry tracing, metrics, and structured logging instrumentation implementing `specs/observability/`.
* **`src/ml_cycle/shared/errors/`**: Standardized domain and transport error hierarchies mapped to API error contracts.

---

## 4. `tests/` — Multi-Layered Spec Verification
Every test layer validates a distinct dimension of `specs/`.

* **`tests/unit/`**: Fast, isolated tests verifying domain entities and use-case rules in `src/ml_cycle/core/`.
* **`tests/integration/`**: Middle-layer tests verifying `src/ml_cycle/adapters/` against real or containerized databases, message brokers, and external sandboxes.
* **`tests/contract/`**: Consumer-driven contract tests (e.g., Pact) and schema compliance checks ensuring `src/` never drifts from `specs/api/` or `specs/data/`.
* **`tests/acceptance/`**: Executable BDD test suites (Cucumber / pytest-bdd / SpecFlow) running the `.feature` files in `specs/behavior/features/`.
* **`tests/e2e/`**: End-to-end smoke tests that run the installed engine as a separate process (`python -m ml_cycle.cli`) and check that a built wheel ships every module and the generated specifications.
* **`tests/performance/`**: Load, stress, and soak tests (k6 / Locust / Gatling) asserting compliance with `specs/architecture/nfr/`.
* **`tests/security/`**: Automated authorization policy tests, fuzzing, and security regression checks validating `specs/security/`.
* **`tests/ai-evals/`**: Automated evaluation runners benchmarking prompts and agents against `specs/ai/evals/`.
* **`tests/fixtures/`**: Canonical test datasets validated against `specs/data/contracts/`.
  * **`tests/fixtures/valid/`**: Golden valid payloads representing standard and edge-case inputs.
  * **`tests/fixtures/invalid/`**: Malformed, out-of-bounds, and unauthorized payloads verifying rejection rules.

---

## 5. `infra/` — Infrastructure-as-Code & Policy Enforcement
Executable infrastructure realizing `specs/infrastructure/` and `specs/security/`.

* **`infra/docker/`**: Multi-stage `Dockerfile` definitions and `docker-compose.yml` environments for local development and integration testing.
* **`infra/iac/`**: Terraform, OpenTofu, or Pulumi modules provisioning cloud resources defined in `specs/infrastructure/`.
* **`infra/k8s/`**: Kubernetes manifests, Helm charts, and Kustomize overlays.
* **`infra/policies/`**: Executable Policy-as-Code rules (OPA/Rego, Kyverno, Sentinel) enforcing security and compliance guardrails.

---

## 6. `tools/` — SDD Automation Tooling
Scripts and configurations powering the spec-to-code lifecycle.

* **`tools/linters/`**: Rulesets and configs (Spectral for OpenAPI/AsyncAPI, Buf for Protobuf, GraphQL Inspector, Gherkin linters) enforcing spec quality and backward compatibility.
* **`tools/generators/`**: Code generation pipelines compiling `specs/` into `src/ml_cycle/generated/` and `docs/rendered/`, and the configuration intake workbook in `assets/`.
* **`tools/validators/`**: CI drift-detection scripts verifying that generated code, schemas, and docs match the current state of `specs/`.
* **`tools/scripts/`**: Developer productivity scripts, release helpers, and spec changelog generators.

---

## 7. `docs/` — Human-Readable Documentation
* **`docs/guides/`**: Onboarding walkthroughs, architecture overviews, and local development tutorials.
* **`docs/runbooks/`**: Incident response procedures and operational playbooks linked to alerts in `specs/observability/alerts/`.
* **`docs/rendered/`**: Auto-built interactive API portals (Redoc / Swagger UI / AsyncAPI HTML) and rendered C4/ERD diagrams (**DO NOT EDIT MANUALLY**).
* **`docs/releases/`**: Breaking-change migration guides and version release notes.

---

## 8. `assets/` — Templates for Users
* **`assets/pipeline_config_intake_template.xlsx`**: Excel questionnaire that a data owner fills in for a new dataset to gather everything `pipeline_config.yaml` needs. Generated from the configuration schema by `tools/generators/make_intake_template.py` (`make intake-template`) (**DO NOT EDIT MANUALLY**; regenerate after schema changes).
