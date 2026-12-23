# Check prompts on every pull request

The action compares the prompt in a pull request with the one on its target branch. It fails the check only when a regression is confirmed.

## Set up

1. Add your Claude API key to the repository as a secret named `ANTHROPIC_API_KEY` (Settings, then Secrets and variables, then Actions). Use a separate key with a spending limit.
2. Commit your prompt and a suite file. `steadyprompt init` creates an example.
3. Add `.github/workflows/prompts.yml`:

```yaml
name: Prompts
on: pull_request
permissions:
  contents: read
concurrency:
  group: prompts-${{ github.ref }}
  cancel-in-progress: true
jobs:
  steadyprompt:
    runs-on: ubuntu-latest
    timeout-minutes: 30
    steps:
      - uses: actions/checkout@v7.0.1
      - uses: OWNER/REPOSITORY@COMMIT # where steadyprompt is published
        with:
          anthropic-api-key: ${{ secrets.ANTHROPIC_API_KEY }}
          budget: 1500
```

4. To block merging, make the `steadyprompt` job a required check in your branch rules. Leave out `paths` filters: a required check that never starts blocks the pull request, and an unchanged prompt costs nothing to check.

## What happens

| Pull request | Check | Cost |
|---|---|---|
| Prompt unchanged | Passes | None |
| Changed, no regression confirmed | Passes | Model calls |
| Changed, regression confirmed | **Fails** | Model calls |
| Changed, some tests unclear | Passes, unless `fail-on-inconclusive` is `true` | Model calls |
| Prompt is new | Passes with a warning, because there is nothing to compare | None |
| Changed, from a fork or Dependabot | Passes with a warning, because GitHub gives these no secrets | None |
| Bad suite file, or the API kept failing | **Fails** | Depends |

A pass with a warning means **not checked**. To test a fork's change, review it and push it to a branch in your own repository.

Every push to a pull request that changes a prompt starts a new paid run. Set `budget` to cap each one.

## Options

| Input | Default | Purpose |
|---|---|---|
| `anthropic-api-key` | | Your Claude API key, from a secret |
| `suite` | `steadyprompt.yaml` | The suite file |
| `baseline` | The target branch, or the suite's baseline file | Branch, tag or commit to compare with |
| `budget` | From the suite file | The most calls to make |
| `fail-on-inconclusive` | `false` | Fail when any test is still unclear |
| `store-outputs` | `true` | Include model outputs in the report |
| `upload-report` | `true` | Attach the HTML report to the run |
| `report-name` | `steadyprompt-report` | Change it when one workflow uses the action twice |

## Security

- **Reports contain your prompts and model outputs.** In a public repository, anyone signed in to GitHub can download them. Set `store-outputs: false` to leave outputs out, or `upload-report: false` to upload nothing.
- **Use the `pull_request` event.** The action refuses `pull_request_target`, which would give your key to code from forks.
- **People who can push branches can use your key**, because they can edit the workflow. That is true of any secret in GitHub Actions.
