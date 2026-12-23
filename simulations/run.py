"""Phase 1 gate: measure both methods against docs/stats-spec.md, section 4.

Run with: uv run python simulations/run.py
Writes docs/simulation-results.md.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # processes already use the cores

import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from steadyprompt.stats.correction import bonferroni
from steadyprompt.stats.policy import FUTILITY_SHARE, LOOKS, detection_rate
from steadyprompt.stats.sequential import (
    Design,
    Outcome,
    anytime_valid,
    group_sequential,
    operating_characteristics,
)

SEED = 20261223
SUITES = 20_000
MARGIN, ALPHA, BETA = 0.30, 0.05, 0.10
SIZES = (1, 10, 20, 50)
RATES = (0.5, 0.8, 0.9, 0.95, 1.0)
DROPS = (0.1, 0.2, 0.3, 0.5)
METHODS = ("A", "B")
NAMES = {"A": "A: group-sequential", "B": "B: anytime-valid"}
OUTPUT = Path(__file__).parent.parent / "docs" / "simulation-results.md"


@dataclass(frozen=True)
class Row:
    method: str
    size: int
    rate: float
    drop: float
    regressed: int
    false_alarm: float  # suites where any unchanged test was called regressed
    detection: float  # share of regressed tests called regressed
    calls: float
    calls_p95: float
    shares: tuple[float, float, float, float]  # regressed, improved, no regression, inconclusive


def smallest(build: Callable[[int], Design]) -> Design:
    """First size reaching 90% detection. Scans upward because detection is not smooth."""
    for n in range(10, 200):
        design = build(n)
        if detection_rate(design, MARGIN) >= 0.90:
            return design
    raise RuntimeError("no design reaches the detection target")


def build_design(job: tuple[str, int]) -> Design:
    method, size = job
    alpha = bonferroni(ALPHA, size)
    if method == "fixed":
        return smallest(lambda n: group_sequential(n, 1, alpha, BETA, MARGIN))
    if method == "A":
        beta = BETA * FUTILITY_SHARE
        return smallest(lambda n: group_sequential(n, LOOKS, alpha, beta, MARGIN))
    return smallest(lambda n: anytime_valid(n, 5, alpha, BETA, MARGIN))


def simulate(job: tuple[str, Design, int, float]) -> list[Row]:
    method, design, size, rate = job
    key = (SEED, METHODS.index(method), size, int(rate * 100))
    rng = np.random.default_rng(np.random.SeedSequence(key))
    scenarios = [(0.0, 0)]
    for drop in DROPS:
        if drop <= rate:
            scenarios += [(drop, k) for k in sorted({1, max(1, size // 4)})]
    rows = []
    for drop, regressed in scenarios:
        candidate = np.full(size, rate)
        candidate[:regressed] -= drop
        candidate = candidate.clip(0, 1)
        outcome = np.zeros((SUITES, size), dtype=np.int8)
        passes_b = np.zeros((SUITES, size), dtype=np.int64)
        passes_c = np.zeros((SUITES, size), dtype=np.int64)
        runs = np.zeros((SUITES, size), dtype=np.int64)
        previous = 0
        for look, table in zip(design.looks, design.tables, strict=True):
            active = outcome == Outcome.CONTINUE
            runs[active] = look
            passes_b += rng.binomial(look - previous, rate, (SUITES, size))
            passes_c += rng.binomial(look - previous, candidate, (SUITES, size))
            outcome[active] = table[passes_b, passes_c][active]
            previous = look
        called = outcome == Outcome.REGRESSED
        calls = 2 * runs.sum(axis=1)
        order = (Outcome.REGRESSED, Outcome.IMPROVED, Outcome.NO_REGRESSION, Outcome.CONTINUE)
        a, b, c, d = (float((outcome == o).mean()) for o in order)
        rows.append(
            Row(
                method,
                size,
                rate,
                drop,
                regressed,
                float(called[:, regressed:].any(axis=1).mean()),
                float(called[:, :regressed].mean()) if regressed else float("nan"),
                float(calls.mean()),
                float(np.quantile(calls, 0.95)),
                (a, b, c, d),
            )
        )
    return rows


def exact_checks(job: tuple[Design, int]) -> tuple[float, float, float]:
    """Worst suite false-alarm rate, worst missed-regression rate, per-test detection."""
    design, size = job
    worst = 0.0
    for part in np.array_split(np.linspace(0, 1, 1001), 10):
        result = operating_characteristics(design, part, part)
        worst = max(worst, float(result.probability(Outcome.REGRESSED).max()))
    baseline = np.linspace(MARGIN, 1, 201)
    missed = operating_characteristics(design, baseline, baseline - MARGIN)
    return (
        1 - (1 - worst) ** size,
        float(missed.probability(Outcome.NO_REGRESSION).max()),
        detection_rate(design, MARGIN),
    )


def percent(value: float) -> str:
    return "-" if np.isnan(value) else f"{value:.1%}"


def main() -> None:
    started = time.perf_counter()
    design_jobs = [(m, s) for m in ("fixed", *METHODS) for s in SIZES]
    with ProcessPoolExecutor(max_workers=max(1, min(12, (os.cpu_count() or 2) // 2))) as pool:
        designs = dict(zip(design_jobs, pool.map(build_design, design_jobs), strict=True))
        checks = pool.map(exact_checks, [(designs[job], job[1]) for job in design_jobs])
        exact = dict(zip(design_jobs, checks, strict=True))
        jobs = [(m, designs[m, s], s, r) for s in reversed(SIZES) for m in METHODS for r in RATES]
        rows = [row for part in pool.map(simulate, jobs) for row in part]
    rows.sort(key=lambda r: (r.method, r.size, r.rate, r.drop, r.regressed))

    def find(method: str, drop: float, regressed: int) -> Row:
        wanted = (method, 20, 0.9, drop, regressed)
        return next(r for r in rows if (r.method, r.size, r.rate, r.drop, r.regressed) == wanted)

    fixed_calls = 2 * 20 * designs["fixed", 20].looks[-1]
    lines = []
    passing = []
    for method in METHODS:
        same, worse = find(method, 0.0, 0), find(method, 0.3, 1)
        alarms = max(r.false_alarm for r in rows if r.method == method and r.regressed == 0)
        exact_alarm = max(exact[method, s][0] for s in SIZES)
        exact_detection = exact[method, 20][2]
        # The simulation and the exact calculation must agree, or neither can be trusted.
        if abs(worse.detection - exact_detection) > 5 * np.sqrt(0.9 * 0.1 / SUITES):
            raise RuntimeError("simulated and exact detection disagree")
        results = [
            (
                "Detection",
                f"{worse.detection:.2%} (exact {exact_detection:.2%})",
                "at least 90%",
                worse.detection >= 0.90,
            ),
            (
                "False alarms, worst case",
                f"{alarms:.2%} (exact {exact_alarm:.2%})",
                "at most 5%",
                max(alarms, exact_alarm) <= ALPHA,
            ),
        ]
        for label, row in (("all unchanged", same), ("one regressed", worse)):
            saving = 1 - row.calls / fixed_calls
            results.append((f"Saving, {label}", f"{saving:.1%}", "at least 40%", saving >= 0.40))
        lines += [
            f"| {NAMES[method]} | {name} | {value} | {need} | {'PASS' if ok else 'FAIL'} |"
            for name, value, need, ok in results
        ]
        if all(ok for *_, ok in results):
            passing.append((same.calls, method))
    decision = f"GO, using method {NAMES[min(passing)[1]]}" if passing else "NO-GO"

    report = [
        "# Simulation Results",
        "",
        "Generated by `uv run python simulations/run.py`. Do not edit by hand.",
        "",
        f"**Decision: {decision}**",
        "",
        f"Seed {SEED}, {SUITES:,} simulated suites per scenario. Definitions are in "
        "[stats-spec.md](stats-spec.md).",
        "",
        "## Gate (20 tests, 90% baseline pass rate)",
        "",
        "| Method | Target | Result | Required | |",
        "|---|---|---|---|---|",
        *lines,
        "",
        "False alarms are the worst case over every suite size and pass rate. "
        f"The fixed-run comparator uses {fixed_calls:,} calls per suite.",
        "",
        "## Designs",
        "",
        "Exact calculations, not simulation. Detection is for one test falling 90% → 60%. "
        '"Missed" is the worst chance of "no regression detected" after a 30-point drop.',
        "",
        "| Method | Tests | Looks (runs per version) | Detection | Suite false alarms | Missed |",
        "|---|---|---|---|---|---|",
    ]
    for (method, size), design in designs.items():
        looks = design.looks
        shown = ", ".join(map(str, looks)) if len(looks) <= 6 else f"every 5 to {looks[-1]}"
        alarm, missed, detection = exact[method, size]
        report.append(
            f"| {NAMES.get(method, 'Fixed-run')} | {size} | {shown} | {percent(detection)} "
            f"| {percent(alarm)} | {percent(missed)} |"
        )
    summary_length = len(report)
    report += [
        "",
        "## All scenarios",
        "",
        '"Regressed tests" is how many tests in the suite really got worse. '
        "Verdict shares cover all tests in the suite.",
        "",
        "| Method | Tests | Baseline | Drop | Regressed tests | False alarms | Detection "
        "| Average calls | 95th pct calls | Regressed | Improved | No regression | Inconclusive |",
        "|" + "---|" * 13,
    ]
    report += [
        f"| {r.method} | {r.size} | {r.rate:.0%} | {r.drop:.0%} | {r.regressed} "
        f"| {percent(r.false_alarm) if r.regressed < r.size else '-'} | {percent(r.detection)} "
        f"| {r.calls:,.0f} | {r.calls_p95:,.0f} | " + " | ".join(map(percent, r.shares)) + " |"
        for r in rows
    ]
    OUTPUT.write_text("\n".join(report) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(report[:summary_length]))
    print(f"\n{len(rows)} scenarios in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
