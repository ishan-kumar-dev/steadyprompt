"""Correction for testing many cases at once."""


def bonferroni(alpha: float, tests: int) -> float:
    """Error rate for each test that keeps the whole suite at or below `alpha`.

    Valid however the tests relate to each other and whenever each one stops.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if tests < 1:
        raise ValueError("tests must be at least 1")
    return alpha / tests
