"""Candidate ranking and champion promotion (FR-MOD-05; specs/ai/evals/regression-metrics-rubric.md)."""

from __future__ import annotations

from dataclasses import dataclass

TIE_DECIMALS = 6
ZERO_BASELINE = 1e-12


@dataclass(frozen=True)
class Ranked:
    """A fitted candidate's selection scores and its declaration order."""

    name: str
    primary: float
    tie_breaker: float | None
    order: int


def rank(candidates: list[Ranked], primary_greater: bool, tie_greater: bool | None) -> list[Ranked]:
    """Best first: primary metric rounded to 6 decimals, then the tie-breaker, then declaration order."""
    def key(c: Ranked) -> tuple[float, float, int]:
        primary = round(c.primary, TIE_DECIMALS)
        tie = 0.0 if c.tie_breaker is None or tie_greater is None else round(c.tie_breaker, TIE_DECIMALS)
        return (-primary if primary_greater else primary, -tie if tie_greater else tie, c.order)

    return sorted(candidates, key=key)


@dataclass(frozen=True)
class Decision:
    """The promotion decision and its inputs."""

    lift_pct: float | None
    promoted: bool


def promote(baseline: float, candidate: float, greater_is_better: bool, min_lift_pct: float) -> Decision:
    """Lift of the top candidate over the baseline and whether it is promoted (inclusive threshold).

    When |baseline| < 1e-12 the lift is undefined and the candidate is promoted only if strictly better.
    """
    better = candidate > baseline if greater_is_better else candidate < baseline
    if abs(baseline) < ZERO_BASELINE:
        return Decision(None, better)
    diff = candidate - baseline if greater_is_better else baseline - candidate
    lift = 100.0 * diff / abs(baseline)
    return Decision(lift, round(lift, 9) >= min_lift_pct)


def beats(score: float, reference: float, greater_is_better: bool) -> bool:
    return score > reference if greater_is_better else score < reference
