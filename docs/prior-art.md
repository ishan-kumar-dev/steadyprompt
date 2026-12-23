# Prior-Tool Check

**Checked:** 2026-12-23, from public documentation, READMEs, one source file and one paper. No tool was installed or run.

## Decision: narrow

Statistical regression testing for prompts **already exists**, and so does early stopping for LLM tests. The project should not claim either as new.

What we did not find is a tool that does all of this together:

1. compares the **candidate directly with the baseline** while sampling adaptively,
2. controls false alarms **jointly** across repeated looks and across all tests in the suite,
3. gives a verdict **per test**, and
4. publishes measured detection and false-alarm rates for that whole procedure.

This is "not found in this search", not proof that none exists.

## Comparison

| Tool | Repeats | Statistical comparison | Adaptive sampling | Inconclusive verdict | CI |
|---|---|---|---|---|---|
| promptfoo | Yes, `--repeat` | None found; pass-rate threshold | None found | None found | Yes |
| DeepEval | Yes, `-r` | None found; side-by-side comparison in Confident AI | None found | None found | Yes |
| PromptVerdict | 3 per case | Bootstrap overall; Fisher per case with Bonferroni | Partly: one retest of 6 samples for suspicious cases | Yes | Yes |
| yardstick | Yes, configurable | Paired bootstrap, McNemar, Holm | None found | Not checked | Yes |
| promptregress | Yes | Paired bootstrap, McNemar and others | Selects cases from history; no early stopping found | Not checked | Yes |
| EvalGate | Not checked | Paired bootstrap | None found | Not checked | Yes |
| NeMo Evaluator | Yes | McNemar, effect-size intervals, power analysis | None found | Not checked | Yes |
| AgentAssay | Yes | Fisher or Z-test, Holm-Bonferroni | **Yes**, SPRT | Yes | Yes |

The EvalGate and NeMo Evaluator rows rely mainly on search summaries of their documentation.

## Closest work

### AgentAssay (paper and package, AGPL-3.0)
Regression testing for multi-step agents, with three-way verdicts and sequential testing. The author reports 78% fewer trials. This is self-reported in a single-author preprint.

Differences from this project:
- Its sequential test (Definition 3.9) checks one version against a **fixed target pass rate**, not against the baseline.
- The baseline comparison and Holm correction are separate steps after sampling stops (its suite algorithm). Our reading is that an ordinary p-value computed after data-dependent stopping does not automatically keep its stated error rate. We have not tested this on their code.
- It targets agent workflows. This project targets single-turn prompts.

### PromptVerdict (MIT)
The closest in purpose: old prompt against new, three verdicts, Fisher's test, Bonferroni and a GitHub Action.

Differences from this project:
- Sample counts are fixed at 3, plus one retest of 6. With 6 samples per version, a test that passes 6/6 on the baseline must fall to 2/6 before one-sided Fisher gives p ≤ 0.05 (p = 0.03), even before correction. Moderate drops in one test will usually be missed.
- Its README says "no regression detected" refers to the overall rate, so a case that fails only sometimes can be missed.
- Its published live benchmark covers two harmful and two harmless changes.

## What this means for the project

- **Do not claim:** first statistical prompt testing, first early stopping for LLM tests, or first three-way verdict.
- **Can claim, if the Phase 1 gate passes:** adaptive baseline-versus-candidate testing for each prompt test, with suite-wide false-alarm control that has been measured.
- **Benchmark (Task 22):** include PromptVerdict's published settings as a comparator, as well as fixed-run testing.
- **Problem statement:** section 4 names only promptfoo and DeepEval. It should also cite AgentAssay and PromptVerdict.
- **Name:** `promptreg` is taken on PyPI by a prompt regression tool that uses LLM-as-judge. The project now uses `steadyprompt`, which was free on PyPI with no GitHub repository of that name on the date above.

## Sources
- promptfoo: [command line](https://github.com/promptfoo/promptfoo/blob/main/site/docs/usage/command-line.md), [GitHub Action](https://github.com/promptfoo/promptfoo-action)
- DeepEval: [flags and configs](https://deepeval.com/docs/evaluation-flags-and-configs), [A/B regression testing](https://www.confident-ai.com/docs/llm-evaluation/dashboards/ab-regression-testing), [CI guide](https://deepeval.com/guides/guides-regression-testing-in-cicd)
- [PromptVerdict](https://github.com/Sanjana177/promptverdict)
- [yardstick](https://github.com/chaudhryfarukh/yardstick)
- [promptregress](https://github.com/balamuruganpg/promptregress)
- [EvalGate](https://github.com/somasekharreddydanda/evalgate-llm)
- [NeMo Evaluator comparison](https://docs.nvidia.com/nemo/evaluator/tutorials/compare.md)
- AgentAssay: [paper](https://arxiv.org/abs/2603.02601), [package](https://pypi.org/project/agentassay/)
- [promptreg](https://github.com/jayanthhs05/promptreg)
