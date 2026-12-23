# Prompt Regression Tool: Implementation Plan

**Goal:** Build a CLI and CI check that tells developers, with stated confidence, whether a prompt change made their LLM feature worse, using as few model calls as possible.

**Approach:** Prove the statistics in simulation first, because every other part depends on them. Then build the engine, CLI, HTML report and GitHub Action on top. A local web dashboard follows the first release.

**Stack:** Python 3.13, uv, Typer + Rich (CLI), Pydantic + PyYAML (config), NumPy (statistics; SciPy in tests only), `anthropic` SDK, SQLite (standard library), Jinja2 (HTML), pytest, Ruff, mypy. The dashboard adds FastAPI + Uvicorn as an optional extra.

**Spec:** [problem-statement.md](../../problem-statement.md)
**Progress:** [PROGRESS.md](../../PROGRESS.md)

**Constraints**
- `stats/` and `models.py` do no I/O: no network, disk or clock access.
- API keys come only from the environment. They are never written to config, the store, reports or logs.
- Automated tests never call a live model. Live tests are opt-in.
- An API error is never counted as a failed test case.
- Every logic change ships with a test. `uv run pytest`, `uv run ruff check` and `uv run mypy src` must pass before a task is done.

The package is named `steadyprompt`. The original working name was already taken on PyPI (see [prior-art.md](../prior-art.md)).

---

## 1. Decisions

### Confirmed by the user
| Decision | Choice |
|---|---|
| Interface | CLI + HTML report first, dashboard as a later phase |
| Language | Python |
| First provider | Anthropic (Claude) |

### Proposed defaults (please review)
The spec leaves these open.

| # | Question | Proposed default |
|---|---|---|
| D1 | What does "90% detected" mean? | For one test falling from 90% to 60% in a 20-test suite, that test is reported regressed at least 90% of the time. Other starting rates and suite sizes are also reported. |
| D2 | What is a false alarm? | Any "regressed" verdict in a suite where nothing changed. False "improved" verdicts are measured and shown separately, since they never block. |
| D3 | "No regression detected" or "inconclusive"? | **No regression detected:** the test looked for a drop of 30 points or more (configurable margin) and did not find one. **Inconclusive:** the budget ran out before either conclusion was reached. |
| D4 | What is the "confidence level"? | The suite-wide error rate (default 5%), plus an interval for each test's change in pass rate. It is not described as "the probability that the prompt got worse". |
| D5 | What is the 40% saving measured against? | A fixed-run design with the same error rate, detection rate and multiple-comparison correction. |
| D6 | Where does the baseline come from? | A git ref (default `main`) or a file path. It is re-run fresh, with runs interleaved with the candidate's, so model drift affects both equally. |
| D7 | Does "inconclusive" block CI? | No. It warns by default; `--fail-on-inconclusive` makes it block. |
| D8 | What is versioned? | Prompt, model and settings together, since the spec covers changes to all three. |

---

## 2. Main risk: the cost of certainty

Estimated runs needed to catch a 30-point drop with **fixed** runs (normal approximation, one-sided 5% suite-wide error, Bonferroni correction, 90% detection):

| Pass rate change | 1 test | 10 tests | 20 tests | 50 tests |
|---|---|---|---|---|
| 100% → 70% | 20 per version | 35 | 39 | 45 |
| 90% → 60% | 31 per version | 55 | 61 | 70 |
| 80% → 50% | 39 per version | 68 | 76 | 87 |

For 20 tests at 90% → 60%, that is about **2,450 calls per suite run**. A 40% saving would still leave about 1,470.

What this means for the build:
- Phase 1 ends in a **go/no-go gate**. If simulation misses the targets, the method or the targets change before the engine is built.
- Unchanged tests must stop early too. They are the majority in most runs, so most of the saving has to come from them.
- The CLI shows an estimated maximum number of calls and cost **before** it spends anything.
- Small budgets will often return "inconclusive". The interface must present that as an honest result and say what to do next.

---

## 3. App architecture

### Layers
```
  CLI (Typer)        GitHub Action        Dashboard (Phase 7)
      |              (runs the CLI)              |
      v                                         | reads only
  Orchestrator (async) ----> Reporters          |
   |      |       |          terminal/JSON/HTML |
   v      v       v                             |
Provider Graders  Stats core                    |
adapters (rules)  (pure functions)              |
   |                                            v
   +---- samples ----> SQLite store <-----------+
```
Dependencies point downward. The statistics core knows nothing about LLMs, so it can be simulated and tested on its own.

### How a run works
1. Load the suite and resolve the baseline (git ref or file) and candidate.
2. Show the estimated maximum calls and cost, and check them against the budget.
3. Run a first batch for every test, alternating baseline and candidate.
4. Grade each output as pass or fail and save it immediately.
5. Ask the statistics core for a verdict on each test: decided, or continue.
6. Run another batch for undecided tests only. Repeat until all are decided or the budget is spent.
7. Mark anything still undecided as inconclusive, write reports and return an exit code.

### Statistics
- **Input:** passes and runs for each version. **Output:** a verdict, an interval, and whether to continue.
- **First candidate:** a group-sequential test, with a fixed number of planned looks and error-spending boundaries. It suits a tool whose maximum budget is known in advance.
- **Alternative:** an anytime-valid test (e-values), which allows checking at any moment but usually needs more runs. Phase 1 simulates both.
- **Correction:** Bonferroni across tests first, because it stays valid when tests stop at different times.

### Data model
| Entity | Key fields |
|---|---|
| `Suite` | name, tests, margin, error rate, budget |
| `PromptVersion` | template, model, settings, source (git ref or path), content hash |
| `TestCase` | id, input variables, graders |
| `Sample` | test id, version, output, pass/fail, grader detail, tokens, latency, stop reason, error |
| `TestResult` | counts per version, interval, verdict, stopping reason |
| `Run` | id, time, both versions, results, cost, tool version |

### Example suite file
```yaml
name: support-triage
baseline: {ref: main}
prompt: prompts/triage.yaml      # template + model + settings
budget: {max_calls: 1500}
tests:
  - id: refund-request
    vars: {message: "I was charged twice"}
    grade:
      - {type: json_field, path: category, equals: billing}
```

### Provider notes (Anthropic)
- `claude-sonnet-5-6` returns a 400 error if a request includes `temperature`, `top_p` or `top_k`. The adapter sends only settings the user wrote and shows API validation errors clearly.
- The SDK retries failed requests itself (2 retries by default). The adapter owns this setting so retries are not doubled.
- Claude model IDs are pinned snapshots, but baselines are still re-run by default (D6), because other conditions can change.
- The Batch API costs 50% less but is asynchronous. It is a later option, not part of v1.

### Security and privacy
- Model outputs are untrusted: escaped in HTML, and stripped of control sequences in the terminal.
- Prompts and outputs may be sensitive. The store lives in `.steadyprompt/`, which `init` adds to `.gitignore`. `--no-store-outputs` keeps only grades.
- The GitHub Action uses the `pull_request` event. Fork PRs have no access to secrets, so they skip with a clear message. It must not use `pull_request_target` to run PR code.

---

## 4. UI/UX

### Principles
1. **Verdict first.** Answer "can I ship this?" before showing any statistics.
2. **Plain language, then detail.** "Passes 58% of the time, down from 92%" comes before intervals.
3. **Never rely on colour alone.** Every verdict has a symbol and a word.
4. **Honest uncertainty.** Inconclusive is not styled as an error and always suggests a next step.
5. **No surprise spending.** Show cost before, during and after a run.

### Verdict language (same on every surface)
| Verdict | Symbol | Colour | Text |
|---|---|---|---|
| Regressed | `✗` | red | "Got worse" |
| Improved | `▲` | blue | "Got better" |
| No regression detected | `✓` | green | "No large drop found" |
| Inconclusive | `?` | amber | "Not enough evidence" |

ASCII symbols are used when the terminal lacks Unicode. `NO_COLOR` is respected.

### CLI commands
| Command | Purpose |
|---|---|
| `steadyprompt init` | Create a working example suite |
| `steadyprompt check` | Validate the suite and estimate cost, with no model calls |
| `steadyprompt run` | Compare versions. Key options: `--baseline`, `--budget`, `--html`, `--json`, `--fail-on-inconclusive` |
| `steadyprompt report <run>` | Rebuild a report from a stored run |
| `steadyprompt dashboard` | Open the local dashboard (Phase 7) |

| Exit code | Meaning |
|---|---|
| 0 | No confirmed regression |
| 1 | Regression confirmed |
| 2 | Usage or config error |
| 3 | Inconclusive, only with `--fail-on-inconclusive` |
| 4 | Run could not be completed (for example, an API failure) |

### Terminal result (illustrative numbers)
```
✗ REGRESSION CONFIRMED   1 of 20 tests got worse

  ✗ refund-request     92% → 58%   change -34 pts  [-52, -14]
  ? angry-customer     80% → 70%   not enough evidence

  ✓ 18 tests: no large drop found (30+ points)

  1,180 of 1,500 calls used · $1.42 · 5% suite-wide error rate
  Next: steadyprompt report 7f3a --html   to see failing outputs
```
During a run, one live line shows tests decided, calls used and cost. In CI, plain log lines replace it.

### HTML report (one page, one file, works offline)
```
+----------------------------------------------------------+
| ✗ Regression confirmed          support-triage · run 7f3a|
| 1 worse · 0 better · 18 no drop · 1 unclear              |
+----------------------------------------------------------+
| What changed: prompt diff, model, settings               |
+----------------------------------------------------------+
| [All] [Worse] [Unclear] [Better] [No drop]     search    |
| ✗ refund-request   92% → 58%    ---o---|                 |
|     > expand: failing outputs, baseline beside candidate |
| ? angry-customer   80% → 70%        --o-|--              |
+----------------------------------------------------------+
| How to read this · settings · calls and cost             |
+----------------------------------------------------------+
```
- Tests are ordered: worse, unclear, better, no drop.
- Each row has a small interval chart with a line at zero.
- Light and dark themes, full keyboard use, WCAG AA contrast, readable at 375 px wide.

### Pull request summary
The Action writes the headline, a table of worse and unclear tests, the cost and a link to the HTML artifact to the job summary.

### Dashboard (Phase 7)
| Screen | Shows |
|---|---|
| Runs | Run history with verdict, suite, versions and cost; filter by suite |
| Run detail | The HTML report's layout and components |
| Test history | One test's pass rate and interval across runs |

It is read-only and served on localhost only. It reuses the report's templates and styles, so no separate frontend build is needed. Empty, loading and error states are part of the design.

---

## 5. File map

| Path | Responsibility |
|---|---|
| `pyproject.toml`, `uv.lock`, `.gitignore` | Project setup |
| `docs/prior-art.md`, `docs/stats-spec.md` | Tool comparison; exact statistical definitions |
| `src/steadyprompt/models.py` | Domain models |
| `src/steadyprompt/stats/{sequential,correction,policy}.py` | Test, correction, verdict and stopping rules |
| `simulations/run.py`, `docs/simulation-results.md` | Go/no-go evidence |
| `src/steadyprompt/config.py` | Suite loading and validation |
| `src/steadyprompt/versions.py` | Resolve baseline and candidate from git or files |
| `src/steadyprompt/providers/{base,fake,anthropic}.py` | Model access |
| `src/steadyprompt/graders.py` | Rule-based grading |
| `src/steadyprompt/store.py` | SQLite persistence |
| `src/steadyprompt/runner.py` | Async orchestration and budget |
| `src/steadyprompt/reporters/{terminal,json,html}.py` | Output formats |
| `src/steadyprompt/reporters/{templates,assets}/` | Shared HTML components and styles |
| `src/steadyprompt/cli.py`, `src/steadyprompt/templates/` | Commands; `init` starter files |
| `action.yml`, `.github/workflows/ci.yml` | GitHub Action; this project's own CI |
| `benchmark/`, `docs/benchmark-results.md` | Live measurement against targets |
| `src/steadyprompt/dashboard/` | Local dashboard |
| `tests/` | Mirrors `src/steadyprompt/` |

---

## 6. Build phases

For tasks that add logic, write the listed tests first and confirm they fail for the expected reason. Then implement, and run the full checks from Constraints.

### Phase 0: Foundations
*Outcome: a working project skeleton and no undefined terms.*

**Task 1: Scaffold.** Depends on: none
- Files: `pyproject.toml`, `uv.lock`, `.gitignore`, `src/steadyprompt/__init__.py`, `tests/test_package.py`, `.github/workflows/ci.yml`
- Steps: check the name on PyPI; `git init`; `uv init --package`; add dependencies and tool config; add one import test
- Done when: pytest, Ruff and mypy all pass locally

**Task 2: Prior-tool check.** Depends on: none
- Files: `docs/prior-art.md`
- Steps: check current promptfoo and DeepEval documentation for repeated runs, statistical comparison, adaptive sampling and CI; cite each finding
- Done when: the document ends with a decision to build, narrow or stop

**Task 3: Statistical contract.** Depends on: 2
- Files: `docs/stats-spec.md`
- Steps: turn D1-D5 into exact numeric definitions; describe both candidate methods; list simulation scenarios
- Done when: every section 6 target can be computed from the definitions, and the user has approved them

### Phase 1: Statistics core and gate
*Outcome: evidence that the targets are achievable.*

**Task 4: Domain models.** Depends on: 1, 3
- Files: `src/steadyprompt/models.py`, `tests/test_models.py`
- Tests: reject passes greater than runs, duplicate test ids, a margin outside 0-1, unknown verdicts
- Done when: all section 3 entities exist and reject invalid data

**Task 5: Sequential test.** Depends on: 1, 3
- Files: `src/steadyprompt/stats/sequential.py`, `tests/stats/test_sequential.py`
- Tests: error rate stays within the limit when checked after every batch; 0% and 100% pass rates work; intervals contain the true change at the stated rate
- Done when: both candidate methods pass

**Task 6: Correction.** Depends on: 1, 3
- Files: `src/steadyprompt/stats/correction.py`, `tests/stats/test_correction.py`
- Tests: hand-worked examples for 1, 10 and 20 tests
- Done when: examples match

**Task 7: Verdict and stopping policy.** Depends on: 4, 5, 6
- Files: `src/steadyprompt/stats/policy.py`, `tests/stats/test_policy.py`
- Tests: one table case for each verdict; stops early when clear; exhausted budget gives inconclusive
- Done when: every input leads to exactly one verdict or "continue"

**Task 8: Simulation gate.** Depends on: 7
- Files: `simulations/run.py`, `docs/simulation-results.md`
- Steps: simulate suites of 1, 10, 20 and 50 tests, starting rates of 80%, 90% and 100%, and drops of 0, 10, 20 and 30 points; compare both methods with the fixed-run design; use a fixed seed and report simulation error
- Done when: the results state GO or NO-GO against each target

> **GATE:** at least 90% detection, at most 5% false-alarm suites, and at least 40% fewer calls. On NO-GO, revise tasks 3 and 5-7 or agree new targets with the user. Do not start Phase 2 before a GO.

### Phase 2: Engine
*Outcome: a full comparison runs from Python, offline or against Claude.*

**Task 9: Config and versions.** Depends on: 4, 8
- Files: `src/steadyprompt/config.py`, `src/steadyprompt/versions.py`, matching tests
- Tests: valid suite loads; errors name the file and field; the baseline is read from a git ref without changing the working tree; a changed model or setting changes the content hash
- Done when: both versions resolve from one suite file

**Task 10: Provider interface and fake.** Depends on: 4, 8
- Files: `src/steadyprompt/providers/{base,fake}.py`, `tests/providers/test_fake.py`
- Tests: the seeded fake reproduces set pass rates and can simulate errors and delays
- Done when: later tasks can run without network access

**Task 11: Anthropic adapter.** Depends on: 10
- Files: `src/steadyprompt/providers/anthropic.py`, `tests/providers/test_anthropic.py`
- Tests (mocked): success, rate limit, timeout, validation error, token usage, refusal and truncated output; unset settings are not sent; the key never appears in errors
- Done when: mocked tests pass, and one opt-in live call succeeds

**Task 12: Graders.** Depends on: 4, 8
- Files: `src/steadyprompt/graders.py`, `tests/test_graders.py`
- Rules: `equals`, `contains`, `not_contains`, `regex`, `json_valid`, `json_field`, `max_length`
- Tests: pass, fail and malformed output for each rule; a slow regex cannot hang a run
- Done when: each result includes a readable reason

**Task 13: Store.** Depends on: 4, 8
- Files: `src/steadyprompt/store.py`, `tests/test_store.py`
- Tests: a run round-trips; an interrupted run keeps finished samples; `--no-store-outputs` behaviour; schema version is recorded
- Done when: a report can be rebuilt from the store alone

**Task 14: Orchestrator.** Depends on: 7, 9, 10, 12, 13
- Files: `src/steadyprompt/runner.py`, `tests/test_runner.py`
- Tests: versions are interleaved; only undecided tests get more runs; the budget is never exceeded with concurrent calls; API errors are not graded; Ctrl+C saves progress
- Done when: an offline run with a seeded 90% → 40% drop reports that test as regressed

### Phase 3: CLI experience
*Outcome: a developer can use the tool every day.*

**Task 15: Terminal and JSON output.** Depends on: 4, 8
- Files: `src/steadyprompt/reporters/{terminal,json}.py`, `tests/reporters/`
- Tests: snapshots of all verdicts, narrow terminals, `NO_COLOR`, ASCII fallback; control sequences in outputs are removed; JSON includes a schema version
- Done when: output matches the section 4 design

**Task 16: `check`, `run` and `report`.** Depends on: 11, 14, 15
- Files: `src/steadyprompt/cli.py`, `tests/test_cli.py`
- Tests: each exit code; cost estimate appears before any call; plain logs in CI; a missing API key gives a one-line fix
- Done when: all three commands work offline, and `run` works live

**Task 17: `init` and quickstart.** Depends on: 16
- Files: `src/steadyprompt/cli.py`, `src/steadyprompt/templates/`, `README.md`
- Steps: generate a small example suite; write the quickstart; time someone new to the tool
- Done when: that person gets a first test running in under 10 minutes

### Phase 4: HTML report
*Outcome: a result that can be shared and understood without the tool.*

**Task 18: Visual design.** Depends on: 8
- Files: `src/steadyprompt/reporters/assets/report.css`, `src/steadyprompt/reporters/templates/`
- Steps: define colours, type, spacing and verdict badges; build static pages for four cases: regression, all clear, mostly inconclusive, and 50 tests
- Done when: the user approves the pages in light, dark and 375 px layouts

**Task 19: HTML reporter.** Depends on: 15, 18
- Files: `src/steadyprompt/reporters/html.py`, `tests/reporters/test_html.py`
- Tests: `<script>` in model output is escaped; no external requests; verdicts match the JSON
- Done when: filters, search and expandable rows work by keyboard, and contrast meets WCAG AA

**Task 20: Connect to the CLI.** Depends on: 17, 19
- Files: `src/steadyprompt/cli.py`, `tests/test_cli.py`
- Done when: `run --html` and `report --html` both write the report

### Phase 5: GitHub Action
*Outcome: confirmed regressions block a pull request.*

**Task 21: Action.** Depends on: 20
- Files: `action.yml`, `docs/github-action.md`
- Steps: wrap the CLI; fetch the baseline ref; write the job summary; upload the HTML report; handle fork PRs
- Done when: in a test repository, a seeded regression fails the check, an unchanged prompt passes, and a fork PR skips with an explanation

### Phase 6: Benchmark and release
*Outcome: measured claims and an installable v1.*

**Task 22: Known-effect benchmark.** Depends on: 16
- Files: `benchmark/`, `docs/benchmark-results.md`
- Comparators: fixed-run testing and PromptVerdict's published settings
- Steps: build prompt pairs, including unchanged ones; estimate their true pass rates with many runs; **get user approval for the estimated cost**; run and measure
- Done when: each target is reported as met or missed, with uncertainty and cost

**Task 23: Release v1.** Depends on: 21, 22
- Files: `pyproject.toml`, `README.md`, `CHANGELOG.md`
- Done when: the built wheel installs and runs in a clean environment. Publishing to PyPI needs the user's approval.

### Phase 7: Local dashboard
*Outcome: run history can be browsed.*

**Task 24: Read-only server.** Depends on: 13, 23
- Files: `src/steadyprompt/dashboard/app.py`, `tests/dashboard/test_app.py`
- Tests: listens on localhost only; rejects unexpected Host headers; has no write routes
- Done when: stored runs are served

**Task 25: Screens.** Depends on: 19, 24
- Files: `src/steadyprompt/dashboard/templates/`, `src/steadyprompt/dashboard/static/`
- Steps: build Runs, Run detail and Test history, including empty and error states
- Done when: verdicts match the JSON, and the Phase 4 accessibility checks pass

**Task 26: `dashboard` command.** Depends on: 25
- Files: `src/steadyprompt/cli.py`, `tests/test_cli.py`
- Done when: one command opens the dashboard, and a missing optional extra gives an install hint

### Tasks that can run in parallel
- Phase 0: 1 and 2
- Phase 1: 4, 5 and 6
- After the gate: 9, 10, 12, 13, 15 and 18
- After 20: 21 and 22

---

## 7. Spec coverage

| Requirement | Tasks |
|---|---|
| Compare approved and changed versions | 9, 14 |
| Four verdicts with a confidence level | 5, 6, 7, 15 |
| Add runs only where unclear, within a budget | 7, 14 |
| Block confirmed regressions | 16, 21 |
| Detection, false-alarm and saving targets | 8 (simulated), 22 (live) |
| First test in under 10 minutes | 17 |
| Rule-based grading, single-turn text | 11, 12 |
| Multiple comparisons, repeated checking | 5, 6, 8 |
| Model changes over time | 9, 14 |
| Check novelty claims | 2 |
| Dashboard (listed as "Later") | 24-26 |

**Not in this plan:** LLM-as-judge grading, other providers, Batch API support, automatic prompt improvement, production monitoring, multi-step agents and model training.

## 8. How to execute
Work in order with `workflow:execute-plan`, updating `PROGRESS.md` after each task. Stop for user review at the end of Phase 0, at the Phase 1 gate, at Task 18 (visual design) and before any paid benchmark.
