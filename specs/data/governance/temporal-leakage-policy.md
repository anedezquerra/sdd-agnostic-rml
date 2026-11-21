# Temporal Leakage Governance Policy

## Principles
Data acquired *after* or *near* the target event must not contaminate the training feature matrix unless explicitly authorized.

## Classification Definitions
1.  **long_before_target**: Variables collected well in advance of the target event. (Safe for training).
2.  **near_target**: Variables collected immediately prior to, during, or shortly after the target event where causality is blurred. (Requires explicit `allow_near_target_in_training: true` override in YAML).
3.  **after_target**: Variables collected definitively after the target event is realized. (Strictly prohibited from training features; allowed only for post-hoc EDA or metadata tracking).

## Enforcement
| Declaration | Effect | Code | Stage |
| :--- | :--- | :--- | :--- |
| `after_target`, `dependency: dependent` | The target; allowed | — | — |
| `after_target`, any other dependency | Stripped from $X$; kept for EDA only | `I-LEAK-001` | `validate` |
| `near_target`, `independent`, opt-in absent or `false` | Hard error; no data is read | `E-LEAK-001` | `validate` |
| `near_target`, `independent`, `allow_near_target_in_training: true` | Included in $X$ | `W-LEAK-001` | `validate` |
| `near_target`, `metadata` | Not in $X$; no opt-in needed | — | — |
| `long_before_target` | No restriction | — | — |

* The Test partition is fixed in `validate` and hidden from EDA by default, so reviewers cannot tune decisions to it (ADR-007). Enabling `analytic_eda.include_test_rows` raises `W-LEAK-002`.
* All `I-LEAK-*` and `W-LEAK-*` notices are listed in a **Leakage Audit Warning** block in every Markdown report (EDA, training, evaluation) and in the inference audit log.
* Governance fields (`acquisition_time`, `allow_near_target_in_training`, `dependency`, `type`) **cannot** be changed through HITL overrides (`E-HITL-002`, ADR-006). Relaxing them requires a new run with an edited base configuration, which leaves an auditable config-hash change.
* Executable scenarios: `specs/behavior/features/leakage-prevention.feature`.
