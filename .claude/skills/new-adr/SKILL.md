---
name: new-adr
description: Write an Architecture Decision Record for ml_cycle in specs/architecture/adr/ with the next number and the existing format, and link it from the specification, FILES.md and the CHANGELOG. Use when a change makes an architectural trade-off (storage, package layout, versioning, leakage, extension points, run identity, security boundaries) or when the user asks to record or revisit a decision.
---

# Write an ADR

ADRs record why the engine is built the way it is; the specification cites them (for example "computed inside the model pipeline (ADR-009)"). An ADR is written **before** the code that follows it, as part of the `spec-change` loop.

## 1. Decide whether it needs one
Write an ADR when the change: chooses between real alternatives with lasting consequences; changes a guarantee (leakage, reproducibility, compatibility, security); adds an extension point or a new kind of artifact; or reverses an earlier ADR. A bug fix, a new option within an existing decision, or a new registry row does not need one.

## 2. Number and file
- Next number: one above the highest in `specs/architecture/adr/` (three digits). Numbers are never reused.
- File name: `NNN-short-kebab-title.md`, for example `010-time-aware-features.md`.
- Superseding an earlier ADR: keep the old file, set its Status to `Superseded by ADR-NNN`, and say in the new one what it replaces.

## 3. Sections (same as the existing ADRs)
```
# ADR NNN: Title in Title Case

## Status
Accepted            (or Proposed, while the pull request is open)

## Context
The problem, the forces and constraints, and what goes wrong without a decision. Cite requirement IDs (FR-…, SEC-…, NFR-…) and earlier ADRs.

## Decision
Numbered, concrete rules the engine follows, specific enough to test. Name the configuration keys, error codes, files and versions involved. State what is out of scope.

## Consequences
What becomes easier, what becomes harder or costs more, residual risks, and what must be checked (tests, spec-lint checks, `make architecture` contracts).
```
Read one or two existing ADRs first (ADR-008 and ADR-009 are good models) and match their level of detail.

## 4. Link it
- Specification: cite `ADR-NNN` where the decision applies, in `specs/agnostic_regression_ml_lifecycle_specification.md` and any contract, NFR or threat-model file it affects.
- New error codes go through `add-error-code`; a configuration change bumps the contract (ADR-008).
- `FILES.md` → section 3, under the ADR list: a `#### [adr/NNN-….md](specs/architecture/adr/NNN-….md)` entry with **Decision** and **Authority: Accepted ADR** lines like the others.
- `CHANGELOG.md` → `[Unreleased]` → Specifications: the ADR and its decision in one sentence.
- If the decision is enforceable by a tool (an import rule, a spec-lint check, a test), add that check in the same pull request and name it under Consequences.

## 5. Check
`python tools/validators/validate_specs.py` (paths and traceability). Then the `spec-change` hand-over; the pull-request template asks whether an ADR was recorded.
