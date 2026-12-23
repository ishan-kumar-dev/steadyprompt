import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import binom

from steadyprompt.stats.sequential import (
    Design,
    Outcome,
    anytime_valid,
    binomial,
    change_intervals,
    group_sequential,
    operating_characteristics,
    score_table,
)

MARGIN = 0.30
# Deliberately off the calibration grid, plus the extremes.
RATES = np.concatenate([[0.0, 0.001, 0.999, 1.0], np.linspace(0.0123, 0.9877, 80)])


@pytest.fixture(scope="module", params=["group_sequential", "anytime_valid"])
def design(request: pytest.FixtureRequest) -> Design:
    if request.param == "group_sequential":
        return group_sequential(n_max=60, looks=6, alpha=0.005, beta=0.10, margin=MARGIN)
    return anytime_valid(n_max=80, batch=5, alpha=0.005, beta=0.10, margin=MARGIN)


def test_score_without_margin_is_the_pooled_z_statistic() -> None:
    # 9/10 v 6/10: 0.3 / sqrt(2/10 * 0.75 * 0.25)
    assert score_table(10, 0.0)[9, 6] == pytest.approx(0.3 / np.sqrt(0.2 * 0.1875))


@pytest.mark.parametrize("passes", [0, 10])
def test_score_is_zero_when_both_versions_are_unanimous(passes: int) -> None:
    assert score_table(10, 0.0)[passes, passes] == 0


@pytest.mark.parametrize(("b", "c"), [(18, 17), (20, 20), (12, 3), (5, 9)])
def test_margin_score_uses_the_restricted_likelihood(b: int, c: int) -> None:
    n = 20

    def negative_log_likelihood(pb: float) -> float:
        pc = pb - MARGIN
        parts = [(b, pb), (n - b, 1 - pb), (c, pc), (n - c, 1 - pc)]
        return -sum(k * np.log(max(p, 1e-300)) for k, p in parts if k)

    pb = minimize_scalar(
        negative_log_likelihood, bounds=(MARGIN, 1), method="bounded", options={"xatol": 1e-10}
    ).x
    pc = pb - MARGIN
    error = np.sqrt((pb * (1 - pb) + pc * (1 - pc)) / n)
    assert score_table(n, MARGIN)[b, c] == pytest.approx(((b - c) / n - MARGIN) / error, abs=1e-3)


def test_false_regression_rate_holds_after_every_look(design: Design) -> None:
    result = operating_characteristics(design, RATES, RATES)
    assert result.probability(Outcome.REGRESSED).max() <= 0.005 * 1.02


def test_false_regression_rate_holds_when_futility_stops_are_ignored(design: Design) -> None:
    result = operating_characteristics(design.without_futility(), RATES, RATES)
    assert result.probability(Outcome.REGRESSED).max() <= 0.005 * 1.02


def test_false_regression_rate_holds_when_the_candidate_is_better(design: Design) -> None:
    result = operating_characteristics(design, RATES * 0.8, RATES * 0.8 + 0.1)
    assert result.probability(Outcome.REGRESSED).max() <= 0.005


def test_false_improvement_rate_holds(design: Design) -> None:
    result = operating_characteristics(design, RATES, RATES)
    assert result.probability(Outcome.IMPROVED).max() <= 0.005 * 1.02


@pytest.mark.parametrize("extra_drop", [0.0, 0.1, 0.3])
def test_missed_regression_limit_holds_at_and_beyond_the_margin(
    design: Design, extra_drop: float
) -> None:
    baseline = np.linspace(MARGIN + extra_drop, 1, 90)
    result = operating_characteristics(design, baseline, baseline - MARGIN - extra_drop)
    assert result.probability(Outcome.NO_REGRESSION).max() <= 0.10 * 1.02


def test_outcomes_account_for_every_possible_result(design: Design) -> None:
    result = operating_characteristics(design, np.array([0.9, 0.5]), np.array([0.6, 0.5]))
    assert sum(result.probability(o) for o in Outcome) == pytest.approx([1, 1])


def test_always_passing_and_always_failing_versions_are_decided(design: Design) -> None:
    result = operating_characteristics(design, np.array([1.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    assert result.probability(Outcome.NO_REGRESSION)[:2] == pytest.approx([1, 1])
    assert result.probability(Outcome.REGRESSED)[2] == pytest.approx(1)


def test_exact_calculation_agrees_with_direct_simulation(design: Design) -> None:
    rng = np.random.default_rng(1)
    trials = 20_000
    outcome = np.full(trials, Outcome.CONTINUE)
    passes = np.zeros((2, trials), dtype=int)
    previous = 0
    for look, table in zip(design.looks, design.tables, strict=True):
        for arm, rate in enumerate((0.9, 0.6)):
            passes[arm] += rng.binomial(look - previous, rate, trials)
        undecided = outcome == Outcome.CONTINUE
        outcome[undecided] = table[passes[0], passes[1]][undecided]
        previous = look
    exact = operating_characteristics(design, np.array([0.9]), np.array([0.6]))
    assert (outcome == Outcome.REGRESSED).mean() == pytest.approx(
        exact.probability(Outcome.REGRESSED)[0], abs=0.012
    )


@pytest.mark.parametrize(
    ("p_b", "p_c"), [(0.9, 0.9), (0.9, 0.6), (0.5, 0.5), (1.0, 0.95), (0.8, 0.7), (0.98, 0.98)]
)
def test_interval_contains_the_true_change_after_stopping(
    design: Design, p_b: float, p_c: float
) -> None:
    result = operating_characteristics(design, np.array([p_b]), np.array([p_c]))
    covered = 0.0
    for look, stopped in zip(design.looks, result.stopped_at, strict=True):
        low, high = change_intervals(look, 0.95, len(design.looks))
        covered += stopped[0][(low <= p_c - p_b) & (p_c - p_b <= high)].sum()
    assert covered >= 0.95


def test_interval_signs_follow_the_direction_of_change() -> None:
    low, high = change_intervals(50, 0.95, 6)
    assert high[45, 10] < 0 < low[10, 45]
    assert (low <= high).all()


@pytest.mark.parametrize(
    "changes", [{"n_max": 0}, {"looks": 0}, {"alpha": 0.0}, {"beta": 1.0}, {"margin": 1.0}]
)
def test_invalid_designs_are_rejected(changes: dict[str, float]) -> None:
    arguments = {"n_max": 20, "looks": 3, "alpha": 0.05, "beta": 0.1, "margin": 0.3} | changes
    with pytest.raises(ValueError):
        group_sequential(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize("rate", [0.0, 0.001, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("n", [1, 13, 75, 200])
def test_binomial_probabilities_match_scipy(n: int, rate: float) -> None:
    expected = binom.pmf(np.arange(n + 1), n, rate)
    assert binomial(n, np.array([rate]))[0] == pytest.approx(expected, abs=1e-13)
