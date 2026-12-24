# Progress

**Project:** Prompt regression testing tool (`steadyprompt`)
**Plan:** [docs/plans/2026-12-23-prompt-regression-tool.md](docs/plans/2026-12-23-prompt-regression-tool.md)
**Status:** Everything in the plan is built. Local models through Ollama were added so that the benchmark can run for free. A 600-call pilot on a local model worked, and the full collection of 12,000 answers is done. Nothing has called Claude or run on GitHub yet.
**Last updated:** 2026-12-24

## Next
1. Finish tasks 11, 16 and 17: run against the live API, and time someone new to the tool (target: under 10 minutes)
2. Finish task 21: push to GitHub, confirm CI passes there, then try a regression, an unchanged prompt and a fork in a test repository
3. Task 22: do the 130 live runs (about 13 hours, can be split over nights), then write the results page
4. Task 23: release (MIT licence added)

## Phases

### Planning
- [x] Problem statement
- [x] Implementation plan with architecture and UI/UX
- [x] Plan approved

### Phase 0: Foundations
- [x] 1. Scaffold
- [x] 2. Prior-tool check: **narrow**
- [x] 3. Statistical contract (approved)

### Phase 1: Statistics core and gate
- [x] 4. Domain models
- [x] 5. Sequential test
- [x] 6. Correction
- [x] 7. Verdict and stopping policy
- [x] 8. Simulation gate
- [x] **GATE: GO** ([results](docs/simulation-results.md))

### Phase 2: Engine
- [x] 9. Config and versions
- [x] 10. Provider interface and fake
- [ ] 11. Anthropic adapter: built, mocked tests pass, live call not yet run
- [x] 12. Graders
- [x] 13. Store
- [x] 14. Orchestrator

### Phase 3: CLI experience
- [x] 15. Terminal and JSON output
- [ ] 16. `check`, `run` and `report`: built and tested offline, live `run` not yet tried
- [ ] 17. `init` and quickstart: built, first-use timing not yet done

### Phase 4: HTML report
- [x] 18. Visual design (approved 2026-12-23)
- [x] 19. HTML reporter
- [x] 20. Connect to the CLI

### Phase 5: GitHub Action
- [ ] 21. Action: built, tested in a simulated job, not yet run on GitHub

### Phase 6: Benchmark and release
- [ ] 22. Known-effect benchmark (cost approval): benchmark local pilot done, full collection on `llama3.2:3b` done, live runs not started
- [ ] 23. Release v1: package and changelog ready, waiting for tasks 21 and 22 and approval to publish

### Phase 7: Local dashboard
- [x] 24. Read-only server
- [x] 25. Screens
- [x] 26. `dashboard` command

## Decisions
| Date | Decision | Reason |
|---|---|---|
| 2026-12-23 | CLI + HTML report first, dashboard later | User's choice; the core is usable sooner |
| 2026-12-23 | Python | User's choice; strong statistics libraries |
| 2026-12-23 | Anthropic as first provider | User's choice |
| 2026-12-23 | Simulate the statistics before building the engine | Rough estimate: about 2,450 calls for a 20-test suite with fixed runs |
| 2026-12-23 | Plan and defaults D1-D8 approved | User's approval |
| 2026-12-23 | Renamed to `steadyprompt` | `promptreg` is taken on PyPI by a similar tool |
| 2026-12-23 | Narrow the claim to adaptive baseline comparison with suite-wide error control | AgentAssay and PromptVerdict already cover much of the original idea |
| 2026-12-23 | Statistical contract approved | User's approval |
| 2026-12-23 | Use method A (group-sequential, up to 6 looks) | Meets all targets in simulation; fewer calls than method B for unchanged tests |
| 2026-12-23 | Spend 70% of the missed-regression allowance on early "no regression" stops | Fewest calls on unchanged tests among the options compared exactly |
| 2026-12-23 | Refusal fallbacks stay off | They would answer with a different model and corrupt the comparison |
| 2026-12-23 | Refusals and truncated outputs are graded, not treated as errors | They are how the prompt really behaves |
| 2026-12-23 | A test is abandoned after 10 failed API calls, and the run is marked incomplete | Outages must not look like regressions |
| 2026-12-23 | When the budget runs short, stop tests rather than shrink every test's plan | Most tests finish early, so shrinking would lose detection for nothing |
| 2026-12-23 | Cost is shown as unknown when the price is not certain | A wrong figure is worse than none |
| 2026-12-23 | `run` makes no calls when the prompt is unchanged, unless `--force` is given | Avoids paying to compare a prompt with itself |
| 2026-12-23 | A low budget triggers a warning with the simulated detection rate | Users should know what they give up before spending |
| 2026-12-23 | SciPy is a test-only dependency | Importing it doubled the start-up time; results are identical without it |
| 2026-12-23 | Approved: replace "No drop of 30+ points" with "No large drop found" on every surface | In a check of 12 simulated suites, half of the passing tests had a 95% interval reaching past -30, because the verdict accepts about a 1 in 10 miss rate |
| 2026-12-24 | The Action skips, with a warning, new prompts and changed prompts from forks or Dependabot | Failing would block pull requests that did nothing wrong, and a warning shows they were not checked |
| 2026-12-24 | The Action refuses `pull_request_target` and pins other actions to exact commits | Both protect the API key |
| 2026-12-24 | Benchmark results can be met, missed or not settled | Small samples cannot prove a 5% limit. The plan only had met or missed |
| 2026-12-24 | 110 live runs on an unchanged prompt | With 60, not even zero false alarms could settle the 5% target |
| 2026-12-24 | PromptVerdict's rules are rebuilt from its code at commit `ee04e86` and replayed on our answers | Same data for every method, without running a third-party tool |
| 2026-12-24 | The dashboard opens the store in SQLite's read-only mode | It cannot change runs, even through a bug |
| 2026-12-24 | The dashboard checks the Host header and has no password | Stops websites reading prompts. Other accounts on the same computer still could, and the README says so |
| 2026-12-24 | Unfinished runs show as "Not finished" in the dashboard | The store cannot tell a running run from a crashed one |
| 2026-12-24 | The benchmark runs on a local model instead of Claude | No money to spend. It tests the statistics on real answers, but says nothing about accuracy with Claude |
| 2026-12-24 | Local models refuse unknown settings, `seed`, cloud models and prompts that do not fit | Ollama would otherwise ignore, repeat, send away or shorten them without saying so |
| 2026-12-24 | Benchmark prompts, tests and targets are fixed from the start of the full local collection | The pilot showed 9 tests falling by 30+ points, so no change was needed. Changing them later would bias the results |
| 2026-12-24 | Flags on the reworded prompt are not counted as false alarms | In the pilot two tests fell by 40 and 60 points, so it may not be harmless on this model. Approved against itself measures false alarms |

## Known limits
- `run` takes several seconds to start on the development machine, mostly loading the Anthropic SDK (about 9 seconds when measured).
- For a 20-test suite, a 30-point drop is caught about 82% of the time from an 80% or 50% baseline, against 90% from a 90% baseline.
- Smaller drops are often missed: from a 90% baseline, 20 points is caught about 52% of the time and 10 points about 8%.
- Cutting a 20-test suite to 25 runs per version lowers detection to about 31%.

## Open questions
- Should section 4 of the problem statement be updated to cite AgentAssay and PromptVerdict?
- Do live models behave like the simulation, with independent runs and stable pass rates? (Task 22)

## Log
- **2026-12-23:** Wrote the implementation plan and this tracker.
- **2026-12-23:** Phase 0: scaffolded the project, checked prior tools, wrote the statistical contract. CI has not run on GitHub.
- **2026-12-23:** Phase 1: built the domain models, both sequential methods, correction and stopping policy. The simulation gate returned GO.
- **2026-12-23:** Phase 2: built suite loading, git baselines, the provider interface, the Claude adapter, graders, storage and the runner. Planning time for 20 tests cut from 6.6s to 0.6s with identical designs.
- **2026-12-23:** Phase 3: built terminal and JSON output, budget estimates, live progress, the `init`, `check`, `run` and `report` commands, and the README.
- **2026-12-23:** Task 18: designed the HTML report. Four review pages are built from real engine runs by `design/preview.py`.
- **2026-12-23:** Tasks 18 to 20: design and wording approved, HTML reporter built, `--html` added to `run` and `report`.
- **2026-12-24:** Task 21: built the GitHub Action, its job summary, a setup guide and a CI self-test that needs no key.
- **2026-12-24:** Phase 6: built the benchmark with a hard spending limit, rehearsed it offline, added the changelog, and tested the built package in a clean environment.
- **2026-12-24:** Phase 7: built the read-only dashboard with run history, run detail and test history, plus the `dashboard` command. Checked in a browser with made-up runs.
- **2026-12-24:** Added local models through Ollama to the tool and the benchmark. Tested with a stand-in only.
- **2026-12-24:** Task 22: ran the 600-call pilot on `llama3.2:3b` for $0, about 0.5 seconds per answer. Approved 166 of 200 correct, reworded 163, harmful 102. Three tests already fail with the approved prompt. Started the full collection.
- **2026-12-24:** Task 22: collected all 12,000 answers for $0. In replays, steadyprompt flagged 0.9% of unchanged suites, caught 100% of the 9 large drops and used 72-77% fewer calls than fixed runs. The reworded prompt really is worse on this model: three tests fell by 33 to 48 points. No sign of drift or linked answers.
