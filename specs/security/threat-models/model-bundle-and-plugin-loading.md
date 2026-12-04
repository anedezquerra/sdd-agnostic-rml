# Threat Model: Model Bundles, Plugins and Configuration Inputs

## Scope
The pipeline is a local batch tool. It runs code that originates outside the package in two places: unpickling `.pkl` model bundles (pickle and joblib execute arbitrary code on load) and importing `paths.custom_metrics_module`. It also turns configuration-supplied names into filesystem paths. This model covers those paths, plus report rendering and spreadsheet parsing, which handle untrusted dataset content. Network services, multi-tenant hosting and data-privacy classification (PII tagging) are out of scope; see "Residual risks".

## Assets
* Integrity of the host running the pipeline (code execution).
* Integrity of model bundles and of predictions derived from them.
* Integrity of the artifact directories (no writes outside configured roots).
* Confidentiality of environment secrets, which must never be copied into artifacts.

## Trust boundaries
1. The configuration files (`pipeline_config.yaml`, HITL overrides) are authored by the operator: **trusted but validated**.
2. Datasets are untrusted content: values are parsed, never executed.
3. Model bundles are trusted **only if** they come from the operator's own `models_dir` and pass integrity checks.
4. The custom-metrics module is operator code inside the project tree.

## Threats (STRIDE) and mitigations

| ID | Threat | STRIDE | Mitigation |
| :--- | :--- | :--- | :--- |
| T1 | A tampered or foreign `.pkl` passed to `predict` / `evaluate` runs attacker code on load | Tampering, Elevation | SEC-01 |
| T2 | `custom_metrics_module` points outside the project (e.g. `/tmp/x.py`, `../../evil.py`, or a symlink escaping the root) | Elevation | SEC-02 |
| T3 | YAML tags (`!!python/object`) execute code during config parsing | Elevation | SEC-03 |
| T4 | Names from configuration or dataset columns (`../../etc`, `a/b`) escape artifact directories via filenames | Tampering | SEC-04 |
| T5 | Environment variables or credentials leak into manifests, bundles or reports | Information disclosure | SEC-05 |
| T6 | Remote URLs in path fields trigger unintended network fetches | Information disclosure, Tampering | SEC-06 |
| T7 | `estimator` strings resolved via arbitrary import paths (`os.system`) | Elevation | SEC-07 |
| T8 | Dataset values (category labels, column names, identifiers) inject Markdown/HTML or links into reports that are later rendered | Tampering, Information disclosure | SEC-08 |
| T9 | A crafted `.xlsx` (a zip of XML) exhausts memory or resolves external entities | Denial of service, Information disclosure | SEC-09 |
| T10 | Feature plugin code (imported in `validate`, embedded in bundles) runs with the engine's privileges, or a bundle's embedded plugin source is swapped | Elevation, Tampering | SEC-02, SEC-10 |

## Security requirements

* **SEC-01 (Bundle integrity):** Every bundle is written with a `.pkl.sha256` sidecar, and its hash is recorded in the run manifest. Before unpickling, the loader recomputes the SHA-256 and compares it with the sidecar: missing bundle or sidecar is `E-PRD-001`, mismatch is `E-SEC-002`; nothing is unpickled in either case. Documentation and CLI help state that bundles must never be accepted from untrusted sources. A sidecar detects accidental corruption and naive tampering, **not** an attacker able to rewrite both files; that residual risk is accepted for a local tool.
* **SEC-02 (Plugin confinement):** `paths.custom_metrics_module` and `feature_engineering.plugins_module` must each be a relative path that, after resolving symlinks, lies inside the project root (the directory containing the configuration file); otherwise `E-SEC-001` in `validate`. Each module's SHA-256 is recorded in the manifest.
* **SEC-03 (Safe YAML):** All YAML is parsed as YAML 1.2 with a safe loader (e.g. `ruamel.yaml` with `typ="safe"`). Python-specific tags and duplicate keys are rejected as `E-CFG-001`.
* **SEC-04 (Filename sanitization):** Names that become filenames are either schema-restricted to `[A-Za-z0-9_-]` (project, model, candidate and metric names) or sanitized to `[a-z0-9_-]` (chart slugs derived from dataset column names). Every artifact path is verified to resolve inside its configured directory before writing, following symlinks; a path that resolves outside is `E-IO-001` and nothing is written.
* **SEC-05 (Secret-free artifacts):** Manifests, bundles and reports contain the resolved configuration and installed package versions only. Environment variables are never captured and configuration values are never environment-interpolated.
* **SEC-06 (Local paths only):** Path fields reject URL schemes at schema level (`E-CFG-002`).
* **SEC-07 (Estimator allow-list):** `estimator` names resolve only through a static registry of supported regressors (scikit-learn, LightGBM, XGBoost). Unknown names are `E-CFG-011`; no dynamic import from configuration strings.
* **SEC-08 (Report escaping):** Every data-derived string written into a Markdown report (column names, category labels, identifiers, feature values, image alt text) is escaped: the Markdown control characters backslash, backtick, `*`, `_`, `[`, `]`, `(`, `)`, `#`, `|`, `<`, `>` and `!` are backslash-escaped, raw HTML is never emitted, and newlines are replaced by spaces. Reports contain only relative links to files the run produced.
* **SEC-09 (Safe spreadsheet parsing):** `.xlsx` input is read with XML entity expansion and external entities disabled (`defusedxml` installed so `openpyxl` uses it) and with a decompressed-size limit of 20× the file size; macros are never executed. Violations are `E-ING-001`.
* **SEC-10 (Embedded plugin code):** Feature plugin source is embedded in bundles only together with its SHA-256; the embedded source is registered only after the bundle passes SEC-01, and only if its recomputed SHA-256 equals the recorded one (otherwise `E-SEC-002`). Plugin modules may import only the standard library, numpy, pandas, scipy and scikit-learn (checked by static import analysis in `validate`, `E-PLG-007`).

## Verification
`tests/security/` covers each requirement: tampered bundle bytes (SEC-01), plugin paths outside the root including symlink escape (SEC-02), a `!!python/object` YAML payload and a duplicate key (SEC-03), a column named `../../x` in a chart (SEC-04), a secret-looking environment variable absent from all artifacts (SEC-05), a URL in `input_data` (SEC-06), `estimator: "os.system"` (SEC-07), a category label `<img src=x onerror=alert(1)>` and `[x](javascript:alert(1))` in a report (SEC-08), an XML-bomb `.xlsx` (SEC-09), and a bundle whose embedded plugin source was edited after hashing (SEC-10).

## Residual risks
* An attacker with write access to `models_dir` can replace a bundle and its sidecar. Mitigate operationally (filesystem permissions) or adopt signed bundles or the `skops` format in a future ADR.
* Reports can include raw identifier and feature values (`top_n_worst_errors`). The configuration has no PII classification yet; datasets containing personal data need a governance spec before reports are shared.
