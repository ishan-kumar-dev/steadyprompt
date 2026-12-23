"""Sequential comparison of two pass rates. See docs/stats-spec.md.

Both methods are expressed as a `Design`: for each planned look, a table giving the
outcome for every possible pair of pass counts. Error rates and expected cost can then
be calculated exactly, without simulation.

Tables are indexed [baseline passes, candidate passes]. "Drop" is baseline minus candidate.
"""

from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from math import comb
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]
Outcomes = NDArray[np.int8]

_TIE = 1e-9
# Shared pass rates over which error limits are enforced (the true rate is unknown).
_RATE_GRID: Floats = np.concatenate([[0.001, 0.005], np.arange(0.01, 0.991, 0.005), [0.995, 0.999]])


class Outcome(IntEnum):
    CONTINUE = 0
    REGRESSED = 1
    IMPROVED = 2
    NO_REGRESSION = 3


@dataclass(frozen=True)
class Design:
    looks: tuple[int, ...]  # runs per version at each look
    tables: tuple[Outcomes, ...]

    def without_futility(self) -> "Design":
        """The same design with "no regression" stops ignored."""
        tables = tuple(
            np.where(t == Outcome.NO_REGRESSION, Outcome.CONTINUE, t).astype(np.int8)
            for t in self.tables
        )
        return Design(self.looks, tables)


@dataclass(frozen=True)
class OperatingCharacteristics:
    """Exact behaviour of a design, one entry per scenario."""

    outcomes: Floats  # [scenario, look, outcome]; CONTINUE only at the last look
    expected_runs: Floats  # per version
    stopped_at: tuple[Floats, ...]  # per look: [scenario, baseline passes, candidate passes]

    def probability(self, outcome: Outcome) -> Floats:
        result: Floats = self.outcomes[:, :, outcome].sum(axis=1)
        return result


def _check(n_max: int, looks: int, alpha: float, beta: float, margin: float) -> None:
    if n_max < 1 or looks < 1:
        raise ValueError("n_max and looks must be at least 1")
    for name, value in (("alpha", alpha), ("beta", beta), ("margin", margin)):
        if not 0 < value < 1:
            raise ValueError(f"{name} must be between 0 and 1")


def _scores(n: int, drop: float | Floats) -> Floats:
    """Farrington-Manning score statistic for "the true drop equals `drop`"."""
    passes = np.arange(n + 1) / n
    p_b, p_c = np.meshgrid(passes, passes, indexing="ij")
    b = -(2 + p_b + p_c + 3 * drop)
    c = drop**2 + drop * (2 * p_b + 2) + p_b + p_c
    d = -p_b * drop * (1 + drop)
    v = b**3 / 216 - b * c / 24 + d / 4
    u = np.copysign(np.sqrt(np.maximum(b**2 / 36 - c / 6, 0)), v)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(u == 0, 0, v / u**3)
        angle = (np.pi + np.arccos(np.clip(ratio, -1, 1))) / 3
        r_b = np.clip(2 * u * np.cos(angle) - b / 6, np.maximum(drop, 0), np.minimum(1 + drop, 1))
        r_c = np.clip(r_b - drop, 0, 1)
        error = np.sqrt((r_b * (1 - r_b) + r_c * (1 - r_c)) / n)
        distance = p_b - p_c - drop
        z = np.where(np.abs(distance) < _TIE, 0.0, distance / error)
    result: Floats = z
    return result


def score_table(n: int, margin: float) -> Floats:
    """Score statistics for "the true drop is `margin`"; large means a bigger drop."""
    return _scores(n, margin)


def binomial(n: int, rates: Floats) -> Floats:
    """Chance of 0 to n passes in n runs, for each rate. SciPy would double the start-up time."""
    passes = np.arange(n + 1)
    ways = np.array([comb(n, k) for k in range(n + 1)], dtype=np.float64)
    result: Floats = ways * rates[:, None] ** passes * (1 - rates[:, None]) ** (n - passes)
    return result


def _step(states: Floats, added: int, p_b: Floats, p_c: Floats) -> Floats:
    """Advance the distribution of pass counts by `added` runs of each version."""

    def transition(rates: Floats) -> Floats:
        size = states.shape[1]
        steps = binomial(added, rates)
        matrix = np.zeros((len(rates), size, size + added))
        for start in range(size):
            matrix[:, start, start : start + added + 1] = steps
        return matrix

    result: Floats = transition(p_b).transpose(0, 2, 1) @ states @ transition(p_c)
    return result


def _calibrate(
    statistics: list[Floats], looks: tuple[int, ...], spend: Floats, p_b: Floats, p_c: Floats
) -> list[Bools]:
    """Largest rejection regions whose cumulative error stays within `spend` for every rate."""
    states: Floats = np.ones((len(p_b), 1, 1))
    spent = np.zeros(len(p_b))
    regions: list[Bools] = []
    previous = 0
    for look, statistic, limit in zip(looks, statistics, spend, strict=True):
        states = _step(states, look - previous, p_b, p_c)
        flat = statistic.ravel()
        # Only positive statistics can be rejected.
        positive = np.flatnonzero(flat > _TIE)
        order = positive[np.argsort(-flat[positive], kind="stable")]
        ordered = flat[order]
        worst = (spent[:, None] + states.reshape(len(p_b), -1)[:, order].cumsum(axis=1)).max(axis=0)
        # Equal statistics are rejected together or not at all.
        ends = np.append(ordered[:-1] - ordered[1:] > _TIE, True)[: ordered.size]
        allowed = np.flatnonzero(ends & (worst <= limit))
        region: Bools = np.zeros(flat.shape, dtype=np.bool_)
        if allowed.size:
            region[order[: allowed[-1] + 1]] = True
        region = region.reshape(statistic.shape)
        spent += states[:, region].sum(axis=1)
        states = np.where(region, 0, states)
        regions.append(region)
        previous = look
    return regions


def _combine(looks: tuple[int, ...], efficacy: list[Bools], futility: list[Bools]) -> Design:
    tables = []
    for worse, safe in zip(efficacy, futility, strict=True):
        table = np.where(safe, Outcome.NO_REGRESSION, Outcome.CONTINUE)
        table = np.where(worse.T, Outcome.IMPROVED, table)
        table = np.where(worse, Outcome.REGRESSED, table)
        tables.append(table.astype(np.int8))
    return Design(looks, tuple(tables))


def group_sequential(
    n_max: int,
    looks: int,
    alpha: float,
    beta: float,
    margin: float,
    efficacy_shape: float = 3.0,
    futility_shape: float = 0.5,
    draft: bool = False,
) -> Design:
    """Method A: planned looks with error-spending boundaries, calibrated exactly.

    A larger shape saves more of the error allowance for later looks. A draft is calibrated on
    fewer pass rates: faster and good for finding a size, but not for making decisions.
    """
    _check(n_max, looks, alpha, beta, margin)
    rates = _RATE_GRID[::5] if draft else _RATE_GRID
    count = min(looks, n_max)
    schedule = tuple(int(np.ceil(n_max * k / count)) for k in range(1, count + 1))
    used = np.array(schedule) / n_max
    efficacy = _calibrate(
        [_scores(n, 0.0) for n in schedule],
        schedule,
        alpha * used**efficacy_shape,
        rates,
        rates,
    )
    baseline = margin + (1 - margin) * np.concatenate([[0], rates, [1]])
    futility = _calibrate(
        [-_scores(n, margin) for n in schedule],
        schedule,
        beta * used**futility_shape,
        baseline,
        baseline - margin,
    )
    return _combine(schedule, efficacy, futility)


def _log_e_values(
    n: int, alternatives: list[tuple[float, float]], nulls: list[tuple[float, float]], slack: Floats
) -> Floats:
    """Log of the average likelihood ratio, for every pair of pass counts."""
    k = np.arange(n + 1)

    def log_ratio(q: float, r: float) -> Floats:
        result: Floats = k * np.log(q / r) + (n - k) * np.log((1 - q) / (1 - r))
        return result

    terms = [
        log_ratio(q_b, r_b)[:, None] + log_ratio(q_c, r_c)[None, :] - n * extra
        for (q_b, q_c), (r_b, r_c), extra in zip(alternatives, nulls, slack, strict=True)
    ]
    result: Floats = np.logaddexp.reduce(np.stack(terms), axis=0) - np.log(len(terms))
    return result


def _margin_nulls(
    alternatives: list[tuple[float, float]], margin: float
) -> tuple[list[tuple[float, float]], Floats]:
    """Closest point with a drop of `margin` to each alternative, and the log of the largest
    expected ratio over that boundary, which is divided out so the e-value is valid."""
    rates = np.linspace(margin, 1, 2001)[1:-1]
    nulls: list[tuple[float, float]] = []
    slack = []
    for q_b, q_c in alternatives:
        likelihood = (
            q_b * np.log(rates)
            + (1 - q_b) * np.log(1 - rates)
            + q_c * np.log(rates - margin)
            + (1 - q_c) * np.log(1 - rates + margin)
        )
        r_b = float(rates[likelihood.argmax()])
        r_c = r_b - margin
        p = np.linspace(margin, 1, 2001)
        expected = (p * q_b / r_b + (1 - p) * (1 - q_b) / (1 - r_b)) * (
            (p - margin) * q_c / r_c + (1 - p + margin) * (1 - q_c) / (1 - r_c)
        )
        nulls.append((r_b, r_c))
        slack.append(max(0.0, float(np.log(expected.max())) + 1e-6))
    return nulls, np.array(slack)


def anytime_valid(n_max: int, batch: int, alpha: float, beta: float, margin: float) -> Design:
    """Method B: e-values, valid at any stopping time."""
    _check(n_max, batch, alpha, beta, margin)
    schedule = (*range(batch, n_max, batch), n_max)
    drops = [
        (q_b, q_b - drop)
        for q_b in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
        for drop in (0.2, 0.3, 0.4, 0.6, 0.8)
        if q_b - drop > 0
    ]
    # The shared rate halfway between the two is the right null for equal group sizes.
    shared = [((q_b + q_c) / 2,) * 2 for q_b, q_c in drops]
    same = [(q, q) for q in (0.02, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99)]
    nulls, slack = _margin_nulls(same, margin)
    no_slack = np.zeros(len(drops))
    efficacy = [_log_e_values(n, drops, shared, no_slack) >= -np.log(alpha) for n in schedule]
    futility = [_log_e_values(n, same, nulls, slack) >= -np.log(beta) for n in schedule]
    return _combine(schedule, efficacy, futility)


def operating_characteristics(design: Design, p_b: Floats, p_c: Floats) -> OperatingCharacteristics:
    """Exact outcome probabilities and expected cost for each pair of true pass rates."""
    states: Floats = np.ones((len(p_b), 1, 1))
    outcomes = np.zeros((len(p_b), len(design.looks), len(Outcome)))
    expected = np.zeros(len(p_b))
    stopped_at = []
    previous = 0
    for index, (look, table) in enumerate(zip(design.looks, design.tables, strict=True)):
        expected += (look - previous) * states.sum(axis=(1, 2))
        states = _step(states, look - previous, p_b, p_c)
        stops = table != Outcome.CONTINUE
        if index == len(design.looks) - 1:
            stops = np.ones_like(stops)
        for outcome in Outcome:
            outcomes[:, index, outcome] = states[:, (table == outcome) & stops].sum(axis=1)
        stopped_at.append(np.where(stops, states, 0))
        states = np.where(stops, 0, states)
        previous = look
    return OperatingCharacteristics(outcomes, expected, tuple(stopped_at))


@lru_cache(maxsize=64)
def change_intervals(n: int, confidence: float, looks: int) -> tuple[Floats, Floats]:
    """Intervals for the change (candidate minus baseline) at every pair of pass counts.

    The allowance for being wrong is split evenly between looks, so the interval holds
    whichever look the test stops at.
    """
    limit = -NormalDist().inv_cdf((1 - confidence) / looks / 2)

    def solve(target: float) -> Floats:
        low: Floats = np.full((n + 1, n + 1), -1.0)
        high: Floats = np.full((n + 1, n + 1), 1.0)
        for _ in range(40):
            middle = (low + high) / 2
            above = _scores(n, middle) > target
            low, high = np.where(above, middle, low), np.where(above, high, middle)
        return (low + high) / 2

    return -solve(-limit), -solve(limit)
