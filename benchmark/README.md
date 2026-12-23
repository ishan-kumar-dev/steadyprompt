# Benchmark

Measures the targets in the [problem statement](../problem-statement.md) on real Claude answers.

| Prompt | Purpose |
|---|---|
| `approved.yaml` | The starting point |
| `reworded.yaml` | The same rules in other words, which should be harmless |
| `harmful.yaml` | A friendlier rewrite that loses three rules |

## Steps

Every step can be stopped and resumed. `--max-cost` limits **total** spending, including earlier steps.

```
uv run python -m benchmark.run estimate                              # free
uv run python -m benchmark.run collect --samples 10 --max-cost 0.50  # pilot, 600 calls
uv run python -m benchmark.run estimate                              # now uses real prices
uv run python -m benchmark.run collect --max-cost LIMIT              # 12,000 calls in total
uv run python -m benchmark.run compare --max-cost LIMIT              # about 103,350 calls
uv run python -m benchmark.run report                                # free
```

After the pilot, check that the harmful prompt really makes some tests fall by 30 points or more. If it does not, change the prompts and start again **before** collecting more. Do not change them after seeing the full results.

1. **Collect** measures each prompt's true pass rate, with 200 answers per test.
2. **Report** replays those answers through each method, so every method sees the same data.
3. **Compare** runs the real tool 110 times on an unchanged prompt and 20 times on the harmful one.

Answers are saved in `benchmark/data/`, which is kept out of git.
