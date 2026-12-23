# Progress

**Project:** Prompt regression testing tool (`steadyprompt`)
**Plan:** [docs/plans/2026-12-23-prompt-regression-tool.md](docs/plans/2026-12-23-prompt-regression-tool.md)
**Status:** Phase 1 done. Gate result: **GO** (method A). Ready for Phase 2.
**Last updated:** 2026-12-23

## Next
1. Phase 2, independent tasks: 9 (config and versions), 10 (provider interface and fake), 12 (graders), 13 (store)
2. Then 11 (Anthropic adapter) and 14 (orchestrator)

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
- [ ] 9. Config and versions
- [ ] 10. Provider interface and fake
- [ ] 11. Anthropic adapter
- [ ] 12. Graders
- [ ] 13. Store
- [ ] 14. Orchestrator

### Phase 3: CLI experience
- [ ] 15. Terminal and JSON output
- [ ] 16. `check`, `run` and `report`
- [ ] 17. `init` and quickstart

### Phase 4: HTML report
- [ ] 18. Visual design (user review)
- [ ] 19. HTML reporter
- [ ] 20. Connect to the CLI

### Phase 5: GitHub Action
- [ ] 21. Action

### Phase 6: Benchmark and release
- [ ] 22. Known-effect benchmark (cost approval)
- [ ] 23. Release v1

### Phase 7: Local dashboard
- [ ] 24. Read-only server
- [ ] 25. Screens
- [ ] 26. `dashboard` command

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

## Known limits
- For a 20-test suite, a 30-point drop is caught about 82% of the time from an 80% or 50% baseline, against 90% from a 90% baseline.
- Smaller drops are often missed: from a 90% baseline, 20 points is caught about 52% of the time and 10 points about 8%.
- Cutting a 20-test suite to 25 runs per version lowers detection to about 31%.

## Open questions
- Should section 4 of the problem statement be updated to cite AgentAssay and PromptVerdict?
- Do live models behave like the simulation, with independent runs and stable pass rates? (Task 22)

## Log
- **2026-12-23:** Wrote the implementation plan and this tracker.
- **2026-12-23:** Phase 0: scaffolded the project, checked prior tools, wrote the statistical contract. Nothing is committed yet; CI has not run on GitHub.
- **2026-12-23:** Phase 1: built the domain models, both sequential methods, correction and stopping policy. The simulation gate returned GO.
