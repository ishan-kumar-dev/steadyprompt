# Statistical Contract

**Status:** approved 2026-12-23. Task 8 measured both methods against these definitions and selected method A: see [simulation-results.md](simulation-results.md).

## 1. Setup

For each test, every run is a pass or a fail.

| Symbol | Meaning | Default |
|---|---|---|
| `p_b`, `p_c` | True pass rate of the baseline and the candidate | unknown |
| `drop` | `p_b - p_c`; positive means worse | unknown |
| `m` | Number of tests in the suite, fixed before the run | from suite |
| `margin` | Drop the test is built to catch | 0.30 |
| `alpha` | Suite-wide false-alarm limit | 0.05 |
| `beta` | Missed-regression limit for each test | 0.10 |
| `n_max` | Most runs per version for one test | calculated |
| `K` | Most looks at the data for one test | 6 |

**Assumptions**
- Runs of a test are independent, and its pass rates do not change during a comparison. Interleaving versions reduces the harm if they do.
- Response caching is off. A cached answer is not a new sample.
- No assumption is made about how tests relate to each other.
- API errors are not samples. They are retried. If they persist, the test has no verdict and the run exits with code 4.

## 2. Verdicts

Checked in this order at each look. The first match stops the test.

| Verdict | Condition | Guarantee |
|---|---|---|
| **Regressed** | Reject "`drop <= 0`" at level `alpha / m`, adjusted for looks | If no test got worse, the chance of any "regressed" verdict in the suite is at most `alpha` |
| **Improved** | Reject "`drop >= 0`" at level `alpha / m`, adjusted for looks | Same limit, as a separate family of checks |
| **No regression detected** | Reject "`drop >= margin`" at level `beta`, adjusted for looks | If a test truly dropped by `margin` or more, the chance of this verdict is at most `beta` |
| **Inconclusive** | Runs or budget exhausted with no match | None |

Consequences to state plainly to users:
- "Regressed" means there is strong evidence of **some** drop. The drop can be smaller than 30 points.
- "No regression detected" does not mean "unchanged". A 15-point drop can receive it.
- Its limit applies **per test**, not across the suite.
- "Improved" is opportunistic. No extra runs are spent looking for improvements.
- The false-alarm limit must hold even if the "no regression" stopping rule is ignored.

## 3. What is reported as confidence

- **Suite:** "at most 5% chance of any false alarm if nothing got worse".
- **Test:** a 95% interval for the change in pass rate, adjusted for looks but not for the number of tests. It can exclude zero without a "regressed" verdict, because the verdict is stricter. The report must explain this.
- **Never:** "95% probability that the prompt got worse".

## 4. Targets, made measurable

**Reference suite:** 20 tests, baseline pass rate 90%.

| Target | Measured as | Pass |
|---|---|---|
| Detection | 19 unchanged tests and one falling 90% → 60%. Share of suites where that test is "regressed" by `n_max` | ≥ 90% |
| False alarms | All tests unchanged. Share of suites with any "regressed" verdict, for every `m` and pass rate in section 6 | ≤ 5% each |
| Saving | `1 - average adaptive calls / fixed-run calls`, on both the all-unchanged and one-regressed suites | ≥ 40% each |

The detection figure counts both early "no regression" stops and exhausted budgets as misses.

**Fixed-run comparator:** the same number of runs for every test, analysed once, with the same score statistic, exact calibration, `alpha / m` correction and margin. Its size is the smallest that reaches 90% detection on the reference suite.

**Budget:** `n_max` is the smallest size that reaches the detection target for the given `m`. If the user's budget is lower, the tool says before running what detection rate that budget can achieve.

## 5. Candidate methods

### A. Group-sequential (first choice)
- Up to `K` looks at evenly spaced sample sizes, equal for both versions.
- Score statistic for the difference between two proportions.
- Boundaries use error spending. They are calibrated by exact binomial calculation, taking the **worst case over a grid of shared pass rates** from 0.01 to 0.99, because the true rate is unknown.
- If both versions have identical all-pass or all-fail results, the statistic is defined as 0.

### B. Anytime-valid (alternative)
- An e-value process for two Bernoulli streams. "Regressed" when it reaches `m / alpha`.
- A second process tests "`drop >= margin`" and stops at `1 / beta`.
- Valid at any stopping time, but expected to need more runs.

**Choice rule:** discard any method that breaks the false-alarm limit. Among the rest that meet detection, choose the one with the fewest average calls on the all-unchanged reference suite.

## 6. Simulation scenarios

| Factor | Values |
|---|---|
| Suite size `m` | 1, 10, 20, 50 |
| Baseline pass rate | 50%, 80%, 90%, 95%, 100% |
| Drop | 0, 10, 20, 30, 50 points, where the result stays at or above 0% |
| Regressed tests per suite | 0, 1, and a quarter of the suite |

- Fixed random seed, recorded in the results.
- At least 20,000 simulated suites for each scenario that decides the gate. This gives a 95% simulation error of about ±0.3 points at a 5% rate and ±0.4 at 90%.
- Per-test error rates are also calculated exactly, as a check on the simulation.
- Also reported: average and 95th-percentile calls, and the share of each verdict.

## 7. Gate rule

- **GO:** one method meets all three targets.
- **NO-GO:** otherwise. Report which target failed and by how much, then ask the user to choose between a larger margin, a higher `alpha`, a lower detection target or a smaller saving.

Targets are not changed after seeing results without recording it in `PROGRESS.md`.
