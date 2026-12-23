# Problem Statement: Regression Detection for LLM Prompts

## Abstract

Small changes to LLM prompts can silently degrade application behaviour, but random variation in outputs makes real regressions difficult to distinguish from noise. Manual checks miss failures, while exhaustive repeated testing is costly. This project proposes a prompt regression testing tool that compares prompt versions statistically, samples adaptively to limit cost, and integrates with CI to block confirmed regressions before release.

## 1. Background

In applications built on large language models (LLMs), prompts act like code: small edits change behaviour across every input. Unlike code, their outputs vary between runs, and many different answers can be correct. Conventional pass/fail unit tests therefore do not transfer directly.

A **regression** is a case that worked before a change and works less reliably after it.

## 2. The Problem

Developers who change a prompt, model or setting cannot reliably tell whether their LLM feature got worse or its output just varied by chance. They either ship regressions or waste time and money on excessive testing.

They face three difficulties:

1. **Hidden regressions.** Fixing one case can break others, and spot-checking a few examples misses them.
2. **Noisy results.** A prompt that passes 90% of the time will show at least one failure in five runs about 41% of the time, even if nothing changed. A fixed pass/fail threshold cannot separate this from a real decline.
3. **Cost of certainty.** More runs reduce the noise, but running every test many times is slow and expensive, even when most results are already clear.

## 3. Who Is Affected

- **Primary:** developers and small teams shipping LLM features without dedicated evaluation infrastructure.
- **Secondary:** end users, who receive wrong or inconsistent answers.

## 4. Gap in Existing Solutions

Tools such as promptfoo and DeepEval support test cases, automated grading and CI. This project focuses on a narrower question: how confident can we be that a change made things worse, and what is the least testing needed to find out?

> **To verify before submission:** check the current features of these tools before claiming novelty.

## 5. Proposed Solution

A command-line tool and CI check that:

- runs a test suite against the approved and changed versions
- reports each test as **regressed**, **improved**, **no regression detected** or **inconclusive**, with a confidence level
- adds runs only where the result is unclear, up to a budget
- blocks the change when a regression is confirmed

## 6. Objectives and Success Criteria

These are proposed targets, to be measured on a benchmark of prompt changes with known effects.

| Objective | Target |
|---|---|
| Catch real regressions (pass rate falls by 30 or more points) | At least 90% detected |
| Avoid false alarms on unchanged prompts | At most 5% of suite runs |
| Reduce model calls compared with fixed-run testing at similar accuracy | At least 40% fewer |
| Easy to adopt | First test running in under 10 minutes |

## 7. Scope

**In scope**

- Single-turn text prompts
- Rule-based grading
- Baseline comparison
- Adaptive sampling
- CLI and GitHub Action

**Later**

- LLM-as-judge grading
- Web dashboard

**Out of scope**

- Automatic prompt improvement
- Production monitoring
- Multi-step agents
- Model training

## 8. Assumptions and Risks

- **Test coverage:** the tool only catches regressions that the test cases cover.
- **Multiple comparisons:** testing many cases at once raises the false-alarm rate, so the statistics must correct for it.
- **Repeated checking:** checking results repeatedly while adding runs also inflates false alarms, so the tool needs a sequential testing method.
- **Model changes:** hosted models can change without notice, so the baseline may need re-running rather than relying on saved scores.
