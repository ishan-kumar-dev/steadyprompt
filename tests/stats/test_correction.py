import pytest

from steadyprompt.stats.correction import bonferroni


@pytest.mark.parametrize(("tests", "expected"), [(1, 0.05), (10, 0.005), (20, 0.0025)])
def test_matches_hand_worked_examples(tests: int, expected: float) -> None:
    assert bonferroni(0.05, tests) == pytest.approx(expected)


@pytest.mark.parametrize(("alpha", "tests"), [(0.05, 0), (0.0, 5), (1.0, 5)])
def test_rejects_invalid_input(alpha: float, tests: int) -> None:
    with pytest.raises(ValueError):
        bonferroni(alpha, tests)
