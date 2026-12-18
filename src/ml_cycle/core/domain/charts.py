"""Visual EDA planning (spec §5.2, FR-VIS-01…03): which declared charts render, how, and on which rows.

Rendering itself is an adapter (ADR-004); this module decides everything that tests and the report rely on:
type compatibility (plot-type-compatibility.csv), the 3-point minimum, the large-data fallback with its
deterministic subsample, the 12-category cap and the file-name slug.
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MATRIX = "specs/behavior/matrices/plot-type-compatibility.csv"
MAX_CATEGORIES = 12
OTHER = "other"
SLUG_LENGTH = 100
ROLES = ("variables", "x", "y", "hue")
FALLBACK_RENDERING = {"scatter_reg": "hexbin_regression", "boxplot_strip": "boxplot_subsampled_strip",
                      "faceted_scatter": "hexbin_per_facet"}


@dataclass
class ChartPlan:
    section: str
    plot_type: str
    roles: dict[str, list[str]]  # role -> variable names, in declaration order
    slug: str
    skip_code: str | None = None  # W-VIS-001 / W-VIS-002
    skip_reason: str | None = None
    rendering: str = "standard"  # or a FALLBACK_RENDERING value
    subsample: np.ndarray | None = None  # positional rows drawn for the fallback layer
    categories: dict[str, list[str]] = field(default_factory=dict)  # capped category axis per role
    seed: int = 0  # random_state, for strip jitter and regression bands

    @property
    def names(self) -> list[str]:
        return [n for role in ROLES for n in self.roles.get(role, [])]

    @property
    def subsample_sha256(self) -> str | None:
        if self.subsample is None:
            return None
        return hashlib.sha256(np.asarray(self.subsample, dtype=np.int64).tobytes()).hexdigest()


def load_matrix(root: Path) -> dict[tuple[str, str], dict[str, str]]:
    with (root / MATRIX).open(encoding="utf-8", newline="") as fh:
        return {(r["plot_type"], r["role"]): r for r in csv.DictReader(fh)}


def slugify(plot_type: str, names: list[str]) -> str:
    """``<plot_type>-<names joined by "-">``, lower-cased, outside [a-z0-9_-] → "_", at most 100 characters (SEC-04)."""
    return re.sub(r"[^a-z0-9_-]", "_", f"{plot_type}-{'-'.join(names)}".lower())[:SLUG_LENGTH]


def declared_charts(visual: dict[str, Any]) -> list[ChartPlan]:
    """Every chart under ``visual_eda.combinations``, in declaration order, with collision-free slugs."""
    plans: list[ChartPlan] = []
    used: dict[str, int] = {}
    for section in ("univariate", "bivariate", "multivariate"):
        for entry in (visual.get("combinations") or {}).get(section) or []:
            roles = {role: ([entry[role]] if isinstance(entry[role], str) else list(entry[role]))
                     for role in ROLES if entry.get(role)}
            base = slugify(entry["plot_type"], [n for role in ROLES for n in roles.get(role, [])])
            used[base] = used.get(base, 0) + 1
            slug = base if used[base] == 1 else f"{base[:SLUG_LENGTH - len(str(used[base])) - 1]}-{used[base]}"
            plans.append(ChartPlan(section, entry["plot_type"], roles, slug))
    return plans


def _allowed(cell: str) -> tuple[set[str], int]:
    """Allowed types and minimum variable count of a matrix cell such as ``numerical (at least 2)``."""
    minimum = int(m.group(1)) if (m := re.search(r"at least (\d+)", cell)) else 1
    return set(cell.split(" ")[0].split("|")), minimum


def capped_categories(series: pd.Series) -> list[str]:
    """The 12 most frequent categories (ties by name), followed by ``other`` when more exist."""
    counts = series.dropna().astype(str).value_counts()
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    shown = [k for k, _ in ordered[:MAX_CATEGORIES]]
    return shown + ([OTHER] if len(ordered) > MAX_CATEGORIES else [])


def cap(series: pd.Series, shown: list[str]) -> pd.Series:
    """Map categories outside ``shown`` to ``other``; missing values stay missing."""
    text = series.astype("string")
    return text.where(text.isna() | text.isin(shown), OTHER)


def _subsample(frame: pd.DataFrame, plan: ChartPlan, limit: int, random_state: int) -> np.ndarray:
    """Deterministic positional subsample of ``limit`` rows; stratified by the category axis for boxplot_strip."""
    rng = np.random.default_rng(random_state)
    n = len(frame)
    if plan.plot_type != "boxplot_strip":
        return np.sort(rng.choice(n, size=limit, replace=False))
    groups = cap(frame[plan.roles["x"][0]], plan.categories.get("x", [])).fillna("<missing>").to_numpy()
    chosen = []
    for group in sorted(set(groups)):
        members = np.flatnonzero(groups == group)
        take = max(1, int(round(limit * len(members) / n)))
        chosen.append(rng.permutation(members)[:take])
    return np.sort(np.concatenate(chosen))[:limit]


def plan_charts(frame: pd.DataFrame, kinds: dict[str, str], cfg: dict[str, Any], matrix: dict[tuple[str, str], dict[str, str]],
                random_state: int) -> list[ChartPlan]:
    """Decide for every declared chart whether and how it renders on ``frame`` (the analysed rows)."""
    visual = cfg.get("visual_eda", {})
    limit = int(visual.get("layout", {}).get("max_plot_rows", 50000))
    plans = declared_charts(visual)
    for plan in plans:
        plan.seed = random_state
        problems = []
        for role, names in plan.roles.items():
            row = matrix.get((plan.plot_type, role))
            if row is None:
                problems.append(f"{plan.plot_type} has no {role} role")
                continue
            allowed, minimum = _allowed(row["allowed_variable_types"])
            wrong = [f"{n} ({kinds.get(n, 'undeclared')})" for n in names if kinds.get(n) not in allowed]
            if wrong:
                problems.append(f"{role} must be {' or '.join(sorted(allowed))}, got {', '.join(wrong)}")
            if len(names) < minimum:
                problems.append(f"{role} needs at least {minimum} variables")
        if problems:
            plan.skip_code, plan.skip_reason = "W-VIS-001", f"{plan.plot_type}: " + "; ".join(problems)
            continue
        if plan.section == "univariate":
            points = min(int(frame[n].notna().sum()) for n in plan.names)
        else:
            points = int(frame[plan.names].notna().all(axis=1).sum())
        if points < 3:
            plan.skip_code, plan.skip_reason = "W-VIS-002", f"{plan.plot_type}: only {points} non-null points"
            continue
        for role, names in plan.roles.items():
            if kinds.get(names[0]) in ("categorical", "ordinal", "boolean") and plan.plot_type != "correlation_heatmap":
                plan.categories[role] = capped_categories(frame[names[0]])
        if len(frame) > limit and plan.plot_type in FALLBACK_RENDERING:
            plan.rendering = FALLBACK_RENDERING[plan.plot_type]
            plan.subsample = _subsample(frame, plan, limit, random_state)
    return plans
