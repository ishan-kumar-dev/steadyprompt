# steadyprompt

Find out whether a prompt change made things worse, or whether the output just varied by chance.

LLM answers change from run to run. A prompt that passes a test 90% of the time will show at least one failure in five runs about 41% of the time, even if nothing changed. `steadyprompt` runs your approved prompt and your changed prompt side by side, adds runs only where the result is unclear, and tells you which tests really got worse.

## Quickstart

You need Python 3.13, [uv](https://docs.astral.sh/uv/) and access to the Claude API, or [a free local model](#use-a-free-local-model).

**1. Install.** From a copy of this repository:

```
uv tool install .
```

**2. Connect to Claude.**

```
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

**3. Create the example** in an empty folder:

```
steadyprompt init
steadyprompt check
```

`check` validates your files and estimates the cost. It never calls a model.

**4. Run it.**

```
steadyprompt run
steadyprompt report
```

The example's changed prompt forgets to ask for JSON, so you should see a regression. `report` shows the failing outputs. Add `--html report.html` to `run` or `report` for a page you can share. Put the JSON instruction back in `prompts/triage.yaml` and run again.

## Use a free local model

You can test prompts without an API key, using a model on your own computer:

1. Install [Ollama](https://ollama.com) and start it.
2. Download a model, for example `ollama pull llama3.2:3b`.
3. In both prompt files, set `model: ollama/llama3.2:3b` and remove Claude settings such as `output_config`.

Your prompts stay on your computer, and models that run in Ollama's cloud are refused. The settings you can use are `max_tokens`, `temperature`, `top_k`, `top_p`, `min_p`, `num_ctx`, `num_gpu`, `num_thread`, `stop`, `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`, `format` and `think`. If a prompt is too long for the model, raise `num_ctx`.

A result only applies to the model you tested. A prompt that works on a local model can still behave differently on Claude.

## Use it on your own prompt

A prompt file holds everything that can change behaviour:

```yaml
model: claude-haiku-5-5
system: Optional system prompt.
settings: {max_tokens: 1024}      # passed to the API as written
template: |
  Sort this message: {{ message }}
```

A suite file (`steadyprompt.yaml`) says what to test:

```yaml
name: support-triage
prompt: prompts/triage.yaml
baseline: {ref: main}             # or {path: prompts/approved.yaml}
budget: {max_calls: 1500}
tests:
  - id: charged-twice
    vars: {message: "I was charged twice."}
    grade:
      - {type: json_field, path: category, equals: billing}
```

With `ref`, the approved prompt is read from that git branch, tag or commit. Your files are not touched.

| Rule | Options | Passes when |
|---|---|---|
| `equals` | `value`, `ignore_case` | the whole output matches, ignoring space around it |
| `contains`, `not_contains` | `value`, `ignore_case` | the text is, or is not, in the output |
| `regex` | `pattern` | the pattern matches anywhere |
| `json_valid` | | the output is valid JSON |
| `json_field` | `path`, `equals` | the field has that value; use `items.0.id` for lists |
| `max_length` | `limit` | the output has at most that many characters |

## Reading the result

| Result | Meaning |
|---|---|
| ✗ Got worse | Strong evidence of a drop. It may be smaller than 30 points. |
| ▲ Got better | Strong evidence of an improvement. |
| ✓ No large drop found | The test looked for a drop of 30 points or more and did not find one. It can miss about 1 to 2 in 10 drops that size, and smaller ones more often. |
| ? Not enough evidence | The runs or the budget ran out first. |

If nothing got worse, the chance of any false alarm in the whole suite is at most 5%. In simulation, a test falling from 90% to 60% is caught about 90% of the time. From an 80% or 50% starting point it is about 82%, and smaller drops are often missed. See [the measurements](docs/simulation-results.md).

You can change these limits in the suite file with `margin` (0.30), `alpha` (0.05) and `beta` (0.10).

## Commands

| Command | Purpose |
|---|---|
| `steadyprompt init [folder]` | Create the example |
| `steadyprompt check` | Validate and estimate, with no model calls |
| `steadyprompt run` | Compare the two versions |
| `steadyprompt report [run]` | Show a stored run again |
| `steadyprompt dashboard` | Browse stored runs in your browser |

Useful options for `run`: `--baseline`, `--budget`, `--html`, `--json`, `--markdown`, `--fail-on-inconclusive`, `--no-store-outputs`.

| Exit code | Meaning |
|---|---|
| 0 | No confirmed regression |
| 1 | Regression confirmed |
| 2 | Something in your files or command needs fixing |
| 3 | Inconclusive, only with `--fail-on-inconclusive` |
| 4 | The run could not be completed |

## Dashboard

The dashboard lists your stored runs and shows how one test did across them. It is an optional extra:

```
uv tool install ".[dashboard]"
steadyprompt dashboard
```

Run it in the folder that holds your `.steadyprompt/` folder. It can't change your runs, and other computers can't reach it. There is no password, so other people signed in to the same computer could open it while it is running. Use `--port` to change the port and `--no-open` to leave your browser alone.

## Pull requests

The GitHub Action fails a pull request when a regression is confirmed. See [how to set it up](docs/github-action.md).

## Privacy

Prompts and outputs are stored in `.steadyprompt/` in the folder where you run the command, and nowhere else. The folder is kept out of git. Use `--no-store-outputs` to keep only the grades. HTML and JSON reports can contain your prompts and outputs too, so take care where you share them.
