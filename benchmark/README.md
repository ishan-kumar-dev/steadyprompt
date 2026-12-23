# Benchmark

Measures the targets in the [problem statement](../problem-statement.md) on real answers.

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

## For free, on your own computer

With [Ollama](https://ollama.com) running, add `--model` to every step:

```
ollama pull llama3.2:3b
uv run python -m benchmark.run --model ollama/llama3.2:3b collect --samples 10
uv run python -m benchmark.run --model ollama/llama3.2:3b estimate      # shows the time needed
uv run python -m benchmark.run --model ollama/llama3.2:3b collect --samples 100
uv run python -m benchmark.run --model ollama/llama3.2:3b report
```

`compare` needs about 100,000 calls, which can take far too long on a laptop. Without it, the report says **Not measured** for the live targets and still compares the methods on the collected answers. Each model has its own results page.

Answers are saved in `benchmark/data/`, which is kept out of git.
