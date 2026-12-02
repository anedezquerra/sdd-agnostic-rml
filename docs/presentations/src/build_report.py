"""Build the 5-page A4 executive report (HTML) for the agnostic regression engine.

Usage: python build_report.py <logo_dir> <out.html>
Diagrams are generated here as inline SVG; fonts are Windows system fonts so the printed PDF keeps
selectable text (Bahnschrift for headings, Segoe UI for body, Consolas for code).
"""
import html
import sys

LOGO_DIR, OUT = sys.argv[1], sys.argv[2]
FULL = "data:image/png;base64," + open(f"{LOGO_DIR}/full.b64").read().strip()
REV = "data:image/png;base64," + open(f"{LOGO_DIR}/rev.b64").read().strip()

RED, GRAY, ORANGE, MOR, STEEL, GREEN = "#FF3300", "#666666", "#FF9900", "#FF8300", "#485458", "#006600"


def esc(s: str) -> str:
    return html.escape(s, quote=False)


def flow(steps, width=698, height=92, loop=None):
    """Horizontal process diagram: steps = [(title, [lines], colour)]."""
    n = len(steps)
    gap = 14
    height = max(height, 44 + max(len(s[1]) for s in steps) * 13.5)
    w = (width - gap * (n - 1)) / n
    out = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" class="flow">',
           '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
           'orient="auto"><path d="M0,0 L10,5 L0,10z" fill="#666"/></marker></defs>']
    for i, (title, lines, col) in enumerate(steps):
        x = i * (w + gap)
        out.append(f'<rect x="{x:.1f}" y="0" width="{w:.1f}" height="{height}" fill="{col}"/>')
        out.append(f'<text x="{x + 8:.1f}" y="20" class="ft">{esc(title)}</text>')
        for k, line in enumerate(lines):
            out.append(f'<text x="{x + 8:.1f}" y="{38 + k * 13.5:.1f}" class="fl">{esc(line)}</text>')
        if i < n - 1:
            out.append(f'<line x1="{x + w + 1:.1f}" y1="{height / 2}" x2="{x + w + gap - 1:.1f}" '
                       f'y2="{height / 2}" stroke="#666" stroke-width="2" marker-end="url(#ah)"/>')
    out.append("</svg>")
    return "".join(out)


def yaml_block(title, text):
    lines = []
    for raw in text.strip("\n").split("\n"):
        comment = ""
        if " #" in raw:
            i = raw.index(" #")
            comment, raw = raw[i:], raw[:i]
        stripped = raw.lstrip(" -")
        lead = raw[: len(raw) - len(stripped)]
        if ":" in stripped:
            key, rest = stripped.split(":", 1)
            body = f'{esc(lead)}<span class="k">{esc(key)}</span>:{esc(rest)}'
        else:
            body = esc(raw)
        if comment:
            body += f'<span class="c">{esc(comment)}</span>'
        lines.append(body)
    return (f'<div class="code"><div class="ch"><b>YAML</b>{esc(title)}</div><pre>' + "\n".join(lines)
            + "</pre></div>")


def shell_block(title, text):
    lines = []
    for raw in text.strip("\n").split("\n"):
        if raw.lstrip().startswith("#"):
            lines.append(f'<span class="c">{esc(raw)}</span>')
        else:
            s = esc(raw)
            if s.startswith("$"):
                s = '<span class="p">$</span>' + s[1:]
            for flag in ("--config", "--stage", "--run-id", "--model", "--input"):
                s = s.replace(flag, f'<span class="k">{flag}</span>')
            lines.append(s)
    return (f'<div class="code"><div class="ch"><b class="sh">SHELL</b>{esc(title)}</div><pre>'
            + "\n".join(lines) + "</pre></div>")


CLI = "python -m ml_cycle.cli --config pipeline_config.yaml"


def phase(num, name, lede, diagram, points, yaml_title, yaml_text, cmd_title, cmd_text):
    pts = "".join(f"<li>{p}</li>" for p in points)
    return f"""
<section class="phase">
  <div class="ph"><span class="chip">PHASE {num}</span><h3>{name}</h3><span class="lede">{lede}</span></div>
  {diagram}
  <div class="pcols">
    <ul class="pts">{pts}</ul>
    <div class="side">{yaml_block(yaml_title, yaml_text)}{shell_block(cmd_title, cmd_text)}</div>
  </div>
</section>"""


def header(section, page):
    return (f'<div class="hdr"><span class="sec">{section}</span>'
            f'<span class="doc">Agnostic Regression ML Lifecycle Engine · Executive report</span>'
            f'<img src="{FULL}" alt="Ternium"></div>'
            f'<div class="ftr"><span>Status as of 27 November 2026 · engine ml_cycle 2.6.0 · configuration contract 2.6</span>'
            f'<span class="pg">{page} / 5</span></div>')


# ---------------------------------------------------------------- page 1
overview = flow([
    ("1 · Validate", ["config & data checks", "partitions fixed"], RED),
    ("2 · EDA", ["Train+Val analysis", "reports & charts"], RED),
    ("3 · Review", ["human decisions", "via overrides file"], MOR),
    ("4 · Train", ["benchmark, tune,", "promote champion"], RED),
    ("5 · Evaluate", ["first look at Test", "diagnostics"], RED),
    ("6 · Predict", ["batch scoring", "with drift audit"], ORANGE),
], height=62)

kpis = [("5", "pipeline stages"), ("12", "YAML config sections"), ("19", "allow-listed estimators"),
        ("14", "derived-feature operations"), ("11", "built-in metrics + custom"),
        ("4×4", "split strategies × CV methods"), ("8", "EDA chart types"), ("109", "stable error / warning codes")]
kpi_html = "".join(f'<div class="kpi"><b>{v}</b><span>{l}</span></div>' for v, l in kpis)

page1 = f"""
<div class="page p1">
  <div class="cover">
    <div class="cmeta"><div>December<br>2026</div><div class="vr">Engine ml_cycle 2.6.0<br>Configuration contract 2.6</div></div>
    <img class="clogo" src="{REV}" alt="Ternium">
    <h1>Agnostic Regression<br>ML Lifecycle Engine</h1>
    <p class="csub">Executive report · technical status of development as of 27 November 2026</p>
  </div>
  <div class="body1">
    <div class="sum">
      <h2>Executive summary</h2>
      <p>One configurable engine (<code>ml_cycle</code>) now covers the full lifecycle of a tabular regression model — from raw data to audited batch predictions — for <b>any dataset</b>, without project-specific code.</p>
      <ul>
        <li><b>Complete:</b> all five stages — validate, eda, train, evaluate, predict — are implemented (engine 2.6.0).</li>
        <li><b>Agnostic by design:</b> a project supplies one <code>pipeline_config.yaml</code> (12 sections) and, optionally, its own metric and feature plugins. An Excel intake workbook converts a data owner’s answers into a validated configuration.</li>
        <li><b>Trustworthy by construction:</b> the Test set is sealed until evaluation, every learned transformation is fitted on training rows only, one seed drives every random step, and every artifact is hashed and traceable.</li>
        <li><b>Human in the loop:</b> reviewers act on EDA findings through an allow-listed overrides file; every change is recorded.</li>
        <li><b>Recommended next step:</b> run a pilot on a first real dataset and measure the performance targets on target hardware.</li>
      </ul>
    </div>
    <div class="kpis"><h2>Key figures</h2><div class="kgrid">{kpi_html}</div></div>
  </div>
  <div class="glance"><h2>The lifecycle at a glance</h2>{overview}
    <p class="note">Every stage writes its artifacts with the same <code>run_id</code> prefix and registers them, with SHA-256 hashes, in a run manifest.</p></div>
  <div class="glance"><h2>Implementation status</h2>
    <table class="st">
      <tr><th>Stage</th><th>Status</th><th>Main outputs</th></tr>
      <tr><td><b>validate</b></td><td><span class="ok">Implemented</span></td><td>validated snapshot, Train / Val (or CV folds) / Test partitions, run manifest, daily JSON Lines log</td></tr>
      <tr><td><b>eda</b></td><td><span class="ok">Implemented</span></td><td>EDA report (8 sections), EDA summary table, one figure per declared chart</td></tr>
      <tr><td><b>train</b></td><td><span class="ok">Implemented</span></td><td>baseline and champion bundles with SHA-256 sidecars, CV metrics, training report, promotion decision</td></tr>
      <tr><td><b>evaluate</b></td><td><span class="ok">Implemented</span></td><td>evaluation report, test residuals, 4 diagnostic plots, bootstrap intervals</td></tr>
      <tr><td><b>predict</b></td><td><span class="ok">Implemented</span></td><td>predictions in input order, inference audit (drift, unseen categories, extrapolation)</td></tr>
    </table>
    <p class="note">Configuration onboarding: an Excel intake workbook, generated from the configuration schema, and a converter that checks every configuration rule.</p></div>
  <div class="ftr"><span>Status as of 27 November 2026 · engine ml_cycle 2.6.0 · configuration contract 2.6</span><span class="pg">1 / 5</span></div>
</div>"""

# ---------------------------------------------------------------- page 2
config_map = flow([
    ("Any tabular dataset", ["CSV · Parquet · Excel", "≤ 1M rows, ≤ 500 cols", "one numerical target"], STEEL),
    ("pipeline_config.yaml", ["variables & roles, leakage", "rules, EDA, partitioning,", "models, metrics, inference"], ORANGE),
    ("ml_cycle engine", ["identical code for", "every project", "+ optional plugins"], RED),
    ("Standard outputs", ["reports & figures, model", "bundles, Parquet data,", "manifest, predictions"], GRAY),
], height=74)

p_validate = phase(
    1, "Validate", "Fail fast before any analysis; fix the partitions once.",
    flow([
        ("Configuration", ["YAML 1.2 safe load", "schema + semantic rules", "leakage, plugins, paths"], RED),
        ("Ingest", ["missing-value sentinels", "type coercion, timezone", "out-of-range actions"], ORANGE),
        ("Data quality", ["primary key, duplicates", "target & weights valid", "category cardinality"], ORANGE),
        ("Snapshot & partition", ["validated Parquet", "Train / Val or CV folds", "/ Test — all hashed"], GRAY),
    ], height=70),
    ["Any error stops the run (exit 1) before a model is fitted; configuration messages name the YAML key path.",
     "Split strategies <code>random</code>, <code>stratified_binned</code>, <code>group</code>, <code>temporal</code>; incompatible split / CV pairs are rejected.",
     "Reference setup: 20% Test, 5-fold stratified CV inside Train+Val."],
    "partitioning", """
partitioning:
  test_size: 0.20
  split_strategy: "stratified_binned"
  cv_strategy:
    enabled: true
    method: "stratified_binned_kfold"
    n_splits: 5""",
    "validate only", f"$ {CLI} --stage validate")

p_eda = phase(
    2, "Exploratory data analysis", "Train+Val rows only; findings are advisory.",
    flow([
        ("Missingness", ["keep / analyse", "imputation / drop"], RED),
        ("Outliers", ["3 methods, weighted", "composite score"], RED),
        ("Target", ["skew, kurtosis,", "normality, advice"], MOR),
        ("Association", ["Pearson, Spearman,", "mutual info, VIF"], MOR),
        ("Charts", ["declared only,", "type-checked"], ORANGE),
        ("Outputs", ["eda-report.md", "summary.parquet"], GRAY),
    ], height=58),
    ["The Test partition is excluded by default, so reviewers never see it before deciding.",
     "Outlier score S = 0.40·MAD-z + 0.25·mean±3σ + 0.35·tail percentiles; flagged when S ≥ 0.60.",
     "Only charts declared in the configuration are drawn (8 types), with deterministic subsampling above 50,000 rows."],
    "analytic_eda (excerpt)", """
analytic_eda:
  include_test_rows: false
  missingness:
    keep_max_pct: 5.0
    impute_max_pct: 40.0
  outlier_detection:
    combined_score_cutoff: 0.60
    training_action: "flag_only\"""",
    "new run, stop after EDA", f"$ {CLI} --stage eda")

page2 = f"""
<div class="page">
  {header("How the engine works", 2)}
  <div class="content">
    <h2>One engine, any dataset: configuration instead of code</h2>
    {config_map}
    <div class="one">
      <div>
        <p class="para">The engine holds no column names, paths or algorithm assumptions. Each variable is declared with a <b>type</b> (9 types), a <b>dependency</b> (independent, dependent, metadata) and an <b>acquisition time</b> relative to the target, which governs leakage. Preprocessing options per variable (imputation, scaling, encoding) are checked against a type-compatibility table.</p>
      </div>
      {shell_block("command line — one entry point", f'''
$ {CLI} --stage all
$ {CLI} --stage train --run-id <run_id>
$ {CLI} --stage predict --model <bundle>.pkl --input new.csv''')}
    </div>
    {p_validate}
    {p_eda}
  </div>
</div>"""

# ---------------------------------------------------------------- page 3
p_review = phase(
    3, "Human review", "Decide after EDA, before training — fully audited.",
    flow([
        ("Run EDA", ["new run; base config", "hash fixed for the run"], RED),
        ("Review report", ["triage, outliers,", "target advice"], GRAY),
        ("Write overrides", ["hitl_overrides.yaml", "allow-listed keys only"], ORANGE),
        ("Continue run", ["train --run-id", "merge + re-validate"], RED),
        ("Audit trail", ["key / before / after", "in manifest & report"], STEEL),
    ], height=58),
    ["Overridable: per-variable preprocessing, <code>exclude_from_training</code>, outlier action, candidate <code>enabled</code>, tuning switch.",
     "Never overridable: acquisition time, dependency, type, partitioning and the seed — leakage rules and partitions stay fixed.",
     "The merged configuration is frozen inside every model bundle."],
    "hitl_overrides.yaml (reference)", """
variables:
  - name: "region_code"
    exclude_from_training: true
analytic_eda:
  outlier_detection:
    training_action: "winsorize\"""",
    "continue the same run", f"$ {CLI} --stage train --run-id <run_id>")

train_diag = flow([
    ("Prepare", ["verify partition", "hashes; merge", "overrides"], STEEL),
    ("Tune", ["Optuna per", "candidate, seeded", "TPE + pruner"], ORANGE),
    ("5-fold benchmark", ["fit preprocessing on", "fold training rows;", "naive · baseline ·", "candidates; score"], RED),
    ("Select", ["rank by rmse", "(tie-breaker mae);", "promote if lift", "≥ 2.0% vs baseline"], RED),
    ("Refit", ["baseline + champion", "on all Train+Val", "rows"], GRAY),
    ("Persist", ["bundles + SHA-256,", "CV metrics, report,", "promotion record"], STEEL),
], height=84)

p_train = phase(
    4, "Train", "From cross-validation folds to a promoted champion.",
    train_diag,
    ["Each model is one pipeline: derived features → column transformer (imputers, encoders, scalers, winsorizer) → estimator; all fitted on training rows of each fold.",
     "19 allow-listed estimators (scikit-learn, LightGBM, XGBoost, CatBoost, NGBoost), seeded and configured deterministically; single, voting and stacking candidates.",
     "Test scores are never used for selection. Warnings flag a lift within CV noise or a champion that does not beat the naive reference."],
    "modeling (excerpt)", """
modeling:
  primary_metric: "rmse"
  tie_breaker_metric: "mae"
  min_baseline_lift_pct: 2.0
  baseline: {name: "baseline_ridge", estimator: "Ridge"}
hyperparameter_tuning:
  n_trials: 50
  timeout_seconds: 1800""",
    "train", f"$ {CLI} --stage train --run-id <run_id>")

promo = """
<svg viewBox="0 0 698 64" width="698" height="64" class="flow">
  <rect x="0" y="0" width="698" height="64" fill="#F4F4F4"/>
  <text x="12" y="22" class="ftd">Promotion rule</text>
  <text x="12" y="42" class="fld">lift % = 100 · (M_baseline − M_candidate) / |M_baseline|   (sign reversed for higher-is-better metrics)</text>
  <text x="12" y="58" class="fld">Promote the top-ranked candidate only if lift ≥ min_baseline_lift_pct; otherwise the baseline is the champion.</text>
</svg>"""

fe = flow([
    ("Derived features", ["14 operations: ratio, log1p,", "bin, group_mean, …", "+ plugin transformers"], ORANGE),
    ("Column transformer", ["imputers · scalers · encoders", "missing indicators", "winsorizing (learned bounds)"], RED),
    ("Estimator", ["from the registry; seeded;", "target transform when", "configured"], GRAY),
], height=60)

page3 = f"""
<div class="page">
  {header("Pipeline phases", 3)}
  <div class="content">
    {p_review}
    {p_train}
    <div class="lbl">Anatomy of one model pipeline</div>
    {fe}
    {promo}
  </div>
</div>"""

# ---------------------------------------------------------------- page 4
p_eval = phase(
    5, "Evaluate", "The first and only look at the sealed Test set.",
    flow([
        ("Verify", ["bundle SHA-256", "before loading"], STEEL),
        ("Score", ["Train+Val · CV ·", "Test, both models"], RED),
        ("Uncertainty", ["bootstrap 1,000", "resamples, 95%"], RED),
        ("Diagnose", ["residuals, 4 plots,", "25 worst errors"], MOR),
        ("Explain", ["permutation imp.,", "SHAP (trees)"], ORANGE),
        ("Report", ["evaluation report", "residuals.parquet"], GRAY),
    ], height=58),
    ["Warning when Test is more than 20% worse than the selection score (possible overfitting or shift).",
     "11 built-in metrics (rmse, mae, r2, mape, huber, …) plus custom metric plugins with a fixed signature.",
     "Share of Test predictions outside the training target range is reported."],
    "evaluation (excerpt)", """
evaluation:
  degradation_warning_pct: 20.0
  bootstrap: {enabled: true, n_resamples: 1000}
  residual_diagnostics:
    top_n_worst_errors: 25
    compute_permutation_importance: true""",
    "evaluate a trained run", f"$ {CLI} --stage evaluate --run-id <run_id>")

p_pred = phase(
    6, "Predict", "Guarded batch inference with a drift audit.",
    flow([
        ("Integrity", ["SHA-256 sidecar", "must match"], STEEL),
        ("Compatibility", ["bundle schema,", "library versions"], GRAY),
        ("Ingest", ["training-time rules", "frozen in bundle"], ORANGE),
        ("Score", ["every row, input", "order, original scale"], MOR),
        ("Audit", ["PSI drift, unseen", "categories, ranges"], RED),
        ("Outputs", ["predictions.parquet", "inference audit"], GRAY),
    ], height=58),
    ["Runs as its own inference run that references the source bundle and its hash.",
     "Population Stability Index per feature against the training profile stored in the bundle; warning at PSI ≥ 0.25.",
     "Plugin code is embedded in the bundle, so prediction never depends on project files."],
    "prediction", """
prediction:
  unknown_columns: "ignore"    # ignore | fail
  drift_psi_warning: 0.25""",
    "score a new batch", f"$ {CLI} --stage predict \\\n      --model artifacts/models/<run_id>-<model>.pkl \\\n      --input data/inference/new_batch.csv")

gov = """
<div class="gov">
  <div class="card r"><h4>Leakage prevention</h4><p>Variables marked <code>after_target</code> never enter the model; <code>near_target</code> needs an explicit opt-in; derived features inherit their inputs’ acquisition time. The Test set is written in validate and first read in evaluate.</p></div>
  <div class="card o"><h4>Reproducibility &amp; audit</h4><p>One <code>random_state</code> seeds splits, folds, models, tuning and bootstrap. Each run records dataset, configuration and overrides hashes, package versions and every artifact’s SHA-256. Identical runs give the same champion and Test metrics to 6 decimals.</p></div>
  <div class="card g"><h4>Security &amp; fail-loud</h4><p>10 threats mitigated (bundle tampering, unsafe YAML, path escapes, report injection, unsafe spreadsheets, …). 109 stable codes — 67 errors, 37 warnings, 5 info — so nothing changes silently. Bundles remain trusted code.</p></div>
</div>"""

page4 = f"""
<div class="page">
  {header("Pipeline phases · governance", 4)}
  <div class="content">
    {p_eval}
    {p_pred}
    <div class="lbl">Governance built into every run</div>
    {gov}
    <div class="lbl">What one run leaves behind</div>
    <div class="code"><div class="ch"><b>FILES</b>artifact layout from the reference paths · &lt;run_id&gt; = yyyy-mm-dd-HHMMSS (UTC)</div><pre>artifacts/
├── manifests/  &lt;run_id&gt;-run-manifest.json                 stage status, hashes, codes, promotion, environment
├── temp/       &lt;run_id&gt;-validated-data / -train / -test / -cv-metrics / -test-residuals .parquet
├── reports/    &lt;run_id&gt;-eda-report.md · -training-report.md · -evaluation-report.md
├── figures/    &lt;run_id&gt;-&lt;chart_slug&gt;.png
└── models/     &lt;run_id&gt;-&lt;model_name&gt;.pkl  +  .pkl.sha256
logs/           yyyy-mm-dd.log (JSON Lines) · &lt;run_id&gt;-inference-audit.json</pre></div>
  </div>
</div>"""

# ---------------------------------------------------------------- page 5
timeline = """
<svg viewBox="0 0 680 118" width="698" height="121" class="flow">
  <line x1="10" y1="52" x2="670" y2="52" stroke="#D4D4D4" stroke-width="6"/>
  <g class="tl">
    <circle cx="40" cy="52" r="7" fill="#FF3300"/><text x="40" y="74" text-anchor="middle" class="ftd">20 Nov</text>
    <text x="40" y="90" text-anchor="middle" class="fld">engine 0.1.0:</text><text x="40" y="102" text-anchor="middle" class="fld">validate stage</text>
    <circle cx="140" cy="52" r="7" fill="#FF3300"/><text x="140" y="40" text-anchor="middle" class="ftd">21 Nov</text>
    <text x="140" y="16" text-anchor="middle" class="fld">train stage</text>
    <circle cx="240" cy="52" r="7" fill="#FF3300"/><text x="240" y="74" text-anchor="middle" class="ftd">22 Nov</text>
    <text x="240" y="90" text-anchor="middle" class="fld">human review</text><text x="240" y="102" text-anchor="middle" class="fld">overrides</text>
    <circle cx="340" cy="52" r="7" fill="#FF3300"/><text x="340" y="40" text-anchor="middle" class="ftd">23 Nov</text>
    <text x="340" y="16" text-anchor="middle" class="fld">eda + evaluate</text>
    <circle cx="440" cy="52" r="10" fill="#FF3300"/><text x="440" y="78" text-anchor="middle" class="ftd">24 Nov</text>
    <text x="440" y="92" text-anchor="middle" class="fld">engine 2.5.0: predict —</text><text x="440" y="104" text-anchor="middle" class="fld">all stages; intake workbook</text>
    <circle cx="540" cy="52" r="10" fill="#FF9900"/><text x="540" y="36" text-anchor="middle" class="ftd">25 Nov</text>
    <text x="540" y="16" text-anchor="middle" class="fld">engine 2.6.0: CatBoost, NGBoost</text>
    <circle cx="640" cy="52" r="7" fill="#666"/><text x="640" y="74" text-anchor="middle" class="ftd">26–27 Nov</text>
    <text x="640" y="90" text-anchor="middle" class="fld">hardening: locked</text><text x="640" y="102" text-anchor="middle" class="fld">versions, layer rules</text>
  </g>
</svg>"""

nexts = flow([
    ("1 · Pilot dataset", ["first real use case;", "data owner fills the", "intake workbook"], RED),
    ("2 · Review cycle", ["agree who reviews", "EDA and signs off", "overrides"], RED),
    ("3 · Measure", ["time validate, eda,", "predict on target", "hardware"], MOR),
    ("4 · Operate", ["trusted storage and", "promotion process", "for model bundles"], ORANGE),
    ("5 · Template", ["reuse pilot config", "and review notes for", "next datasets"], GRAY),
], height=70)

page5 = f"""
<div class="page">
  {header("Status &amp; outlook", 5)}
  <div class="content">
    <div class="lbl">Development milestones — eight days from first stage to full lifecycle</div>
    {timeline}
    <div class="lbl">Assessment</div>
    <div class="pc">
      <div class="pros"><h4>Pros</h4><ul>
        <li><b>Reusable</b> — a new dataset needs configuration, not code</li>
        <li><b>Leakage-safe</b> — Test sealed; fitting on training rows only</li>
        <li><b>Reproducible</b> — one seed; identical runs, identical results</li>
        <li><b>Auditable</b> — hashed artifacts; every override recorded</li>
        <li><b>Extensible</b> — estimators, derived features, plugins</li>
        <li><b>Comparable</b> — same reports and metrics for every project</li></ul></div>
      <div class="cons"><h4>Cons</h4><ul>
        <li><b>Large configuration</b> — 12 sections (eased by the intake workbook)</li>
        <li><b>Bounded scale</b> — in memory, one machine, ≤ 1M rows tested</li>
        <li><b>Batch only</b>, <b>regression only</b> — no real-time serving</li>
        <li><b>No time-aware features</b> — lags, rolling windows not yet</li>
        <li><b>Bundles are trusted code</b> — must be stored securely</li>
        <li><b>Not yet proven on production data</b> — targets not measured</li></ul></div>
    </div>
    <div class="lbl">Next steps (proposed)</div>
    {nexts}
    <p class="note"><b>Pilot exit criteria:</b> one real dataset taken through validate → eda → review → train → evaluate, a champion accepted by the business owner, and a first batch scored with its drift audit. Performance targets to verify: validate on 100k × 50 &lt; 60 s, eda &lt; 5 min, predict on 100k rows &lt; 60 s.</p>
    <div class="lbl">Future work (candidate directions, not an approved roadmap)</div>
    <div class="fw">
      <div><b>Time-aware features</b><span>lags, rolling windows and cumulative statistics with time-aware folds — deferred so far</span></div>
      <div><b>More estimators</b><span>registry grows additively, if each new model can be seeded deterministically</span></div>
      <div><b>Drift over time</b><span>trend per-feature PSI across inference batches to signal retraining</span></div>
      <div><b>Wider scope</b><span>classification, real-time scoring, larger-than-memory data — today’s non-goals</span></div>
    </div>
    <div class="dec"><h4>Proposed decisions to start the pilot</h4><ol>
      <li>Select the pilot regression use case and name its data owner, who fills the intake workbook.</li>
      <li>Nominate the reviewer(s) who read the EDA report and sign off the overrides before training.</li>
      <li>Confirm the target hardware for the performance measurements and the trusted storage for model bundles.</li></ol></div>
  </div>
</div>"""

CSS = f"""
@page {{ size: A4; margin: 0; }}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ background: #fff; }}
body {{ font-family: "Segoe UI", Arial, sans-serif; color: #3D3D3D; font-size: 10.5px; line-height: 1.38;
       -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
.page {{ width: 210mm; height: 297mm; position: relative; overflow: hidden; page-break-after: always; break-after: page; }}
h1, h2, h3, h4, .lbl, .chip, .sec, .kpi b {{ font-family: Bahnschrift, "Arial Narrow", Arial, sans-serif; font-stretch: condensed; }}
code {{ font-family: Consolas, monospace; font-size: .92em; background: #EFEFEF; padding: 0 3px; color: {STEEL}; }}
/* cover */
.cover {{ background: {RED}; color: #fff; height: 300px; position: relative; padding: 34px 48px; }}
.cmeta {{ display: flex; gap: 14px; font-size: 11px; line-height: 1.35; }}
.cmeta .vr {{ border-left: 1.5px solid #fff; padding-left: 14px; }}
.clogo {{ position: absolute; top: 30px; right: 48px; height: 42px; }}
.cover h1 {{ font-size: 54px; font-weight: 600; line-height: 1.0; margin-top: 68px; }}
.csub {{ font-size: 15px; margin-top: 16px; }}
.body1 {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 26px; padding: 26px 48px 0; }}
h2 {{ font-size: 21px; font-weight: 600; color: {GRAY}; margin-bottom: 8px; }}
.sum p {{ font-size: 11.3px; margin-bottom: 8px; }}
.sum ul {{ padding-left: 15px; }} .sum li {{ font-size: 11px; margin: 5px 0; }}
.kgrid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
.kpi {{ background: #F4F4F4; border-top: 3px solid {RED}; padding: 7px 9px; }}
.kpi:nth-child(n+5) {{ border-top-color: {ORANGE}; }}
.kpi b {{ display: block; font-size: 28px; font-weight: 600; color: {RED}; line-height: 1; }}
.kpi:nth-child(n+5) b {{ color: {ORANGE}; }}
.kpi span {{ font-size: 10px; }}
.glance {{ padding: 22px 48px 0; }}
.note {{ font-size: 10px; color: {GRAY}; margin-top: 6px; }}
/* header/footer */
.hdr {{ height: 40px; display: flex; align-items: center; border-bottom: 1px solid #DDD; padding: 0 48px 0 0; }}
.hdr::before {{ content: ""; width: 40px; height: 40px; background: {RED}; margin-right: 12px; }}
.hdr .sec {{ font-size: 14px; font-weight: 600; color: {RED}; text-transform: uppercase; letter-spacing: .06em; }}
.hdr .doc {{ font-size: 10px; color: {GRAY}; margin-left: 12px; padding-left: 12px; border-left: 1px solid #CCC; }}
.hdr img {{ margin-left: auto; height: 22px; }}
.ftr {{ position: absolute; left: 48px; right: 48px; bottom: 16px; display: flex; justify-content: space-between;
        font-size: 9px; color: {GRAY}; border-top: 1px solid #DDD; padding-top: 6px; }}
.ftr .pg {{ color: {RED}; font-weight: 600; }}
.content {{ padding: 16px 48px 0; }}
.content > h2 {{ font-size: 20px; }}
.para {{ font-size: 10.6px; }}
.one {{ display: flex; flex-direction: column; gap: 8px; margin: 10px 0 4px; }}
.one .para {{ font-size: 11px; }}
/* phases */
.phase {{ margin-top: 14px; }}
.ph {{ display: flex; align-items: baseline; gap: 10px; margin-bottom: 6px; border-bottom: 2px solid {RED}; padding-bottom: 3px; }}
.chip {{ background: {RED}; color: #fff; font-size: 11px; font-weight: 600; padding: 1px 7px; letter-spacing: .05em; }}
.ph h3 {{ font-size: 18px; font-weight: 600; color: {GRAY}; }}
.ph .lede {{ font-size: 10.5px; color: {GRAY}; font-style: italic; }}
.pcols {{ display: grid; grid-template-columns: 1fr 1.08fr; gap: 14px; margin-top: 7px; }}
.pts {{ padding-left: 14px; }} .pts li {{ margin: 0 0 4px; font-size: 10.3px; }}
.side {{ display: flex; flex-direction: column; gap: 5px; }}
.code {{ background: #3B4448; color: #fff; }}
.code .ch {{ background: #2F373A; color: #C9D0D2; font-family: Consolas, monospace; font-size: 8.5px; padding: 3px 8px; display: flex; gap: 6px; align-items: center; }}
.code .ch b {{ background: {RED}; color: #fff; font-size: 7.5px; padding: 0 4px; }}
.code .ch b.sh {{ background: {ORANGE}; }}
.code pre {{ font-family: Consolas, monospace; font-size: 8.8px; line-height: 1.4; padding: 5px 9px; white-space: pre; }}
.code .k {{ color: #FFB84D; }} .code .c {{ color: #A9B2B5; font-style: italic; }} .code .p {{ color: {RED}; font-weight: 700; }}
svg.flow {{ display: block; font-family: "Segoe UI", Arial, sans-serif; margin-top: 4px; }}
.ft {{ font-family: Bahnschrift, "Arial Narrow", Arial; font-stretch: condensed; font-weight: 600; font-size: 13.5px; fill: #fff; }}
.fl {{ font-size: 9.8px; fill: #fff; }}
.ftd {{ font-family: Bahnschrift, "Arial Narrow", Arial; font-stretch: condensed; font-weight: 600; font-size: 11.5px; fill: {GRAY}; }}
.fld {{ font-size: 9.2px; fill: #3D3D3D; }}
.lbl {{ font-size: 13px; font-weight: 600; color: {GRAY}; text-transform: uppercase; letter-spacing: .04em; margin: 14px 0 4px; }}
.lbl::before {{ content: ""; display: inline-block; width: 12px; height: 3px; background: {RED}; vertical-align: middle; margin-right: 7px; }}
.gov {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
.card {{ background: #F4F4F4; border-left: 4px solid {GRAY}; padding: 8px 10px; }}
.card.r {{ border-left-color: {RED}; }} .card.o {{ border-left-color: {ORANGE}; }} .card.g {{ border-left-color: {STEEL}; }}
.card h4 {{ font-size: 14px; font-weight: 600; color: {GRAY}; margin-bottom: 3px; }}
.card p {{ font-size: 9.8px; }}
.pc {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
.pros, .cons {{ background: #F4F4F4; padding: 8px 12px; border-top: 4px solid {GREEN}; }}
.cons {{ border-top-color: {RED}; }}
.pc h4 {{ font-size: 16px; font-weight: 600; color: {GREEN}; margin-bottom: 2px; }}
.cons h4 {{ color: {RED}; }}
.pc ul {{ padding-left: 13px; }} .pc li {{ font-size: 10px; margin: 2px 0; }}
.st {{ width: 100%; border-collapse: collapse; }}
.st th {{ font-family: Bahnschrift, Arial; font-stretch: condensed; text-align: left; font-size: 11px; color: {GRAY}; text-transform: uppercase; border-bottom: 2px solid {RED}; padding: 4px 6px; }}
.st td {{ font-size: 10.3px; padding: 4px 6px; border-bottom: 1px solid #E2E2E2; vertical-align: top; }}
.ok {{ background: {GREEN}; color: #fff; font-size: 9px; font-weight: 600; padding: 1px 6px; white-space: nowrap; }}
.dec {{ margin-top: 14px; background: {RED}; color: #fff; padding: 10px 14px; }}
.dec h4 {{ font-size: 15px; font-weight: 600; margin-bottom: 4px; }}
.dec ol {{ padding-left: 16px; }} .dec li {{ font-size: 10.5px; margin: 2px 0; }}
.fw {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }}
.fw div {{ background: #F4F4F4; border-top: 3px solid {ORANGE}; padding: 7px 9px; }}
.fw div:last-child {{ border-top-color: {GRAY}; }}
.fw b {{ display: block; font-family: Bahnschrift, Arial; font-stretch: condensed; font-size: 13px; color: {GRAY}; }}
.fw span {{ font-size: 9.6px; }}
"""

doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Agnostic Regression Engine — Executive Report</title>
<style>{CSS}</style></head><body>
{page1}{page2}{page3}{page4}{page5}
</body></html>"""
open(OUT, "w", encoding="utf-8").write(doc)
print("written", OUT, len(doc))
