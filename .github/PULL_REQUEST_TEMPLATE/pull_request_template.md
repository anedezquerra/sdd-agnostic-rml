## Summary
<!-- Link the corresponding Spec Change or Bug issue: Closes #123 -->

## Spec-Driven Development Checklist
- [ ] **Specs Updated First**: Relevant contracts/features in `specs/` were created or updated before code changes.
- [ ] **Spec Linting Passed**: Ran `make spec-lint` with zero style or breaking-change violations.
- [ ] **Codegen Synchronized**: Ran `make codegen` and committed updated artifacts in `src/ml_cycle/generated/` and `docs/rendered/`.
- [ ] **ADR Recorded**: Added an Architecture Decision Record in `specs/architecture/adr/` (if architectural trade-offs were made).
- [ ] **Verification Suites**: Added/updated tests in `tests/contract/`, `tests/unit/`, `tests/integration/`, and `tests/acceptance/`.
