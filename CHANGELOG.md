# Changelog

## 0.1.0 (unreleased)

First version.

- Compare two versions of a Claude prompt and find out which tests really got worse.
- Extra runs only for tests that are still unclear, with a limit on false alarms across the whole suite.
- Seven grading rules, call budgets, and cost estimates before any spending.
- `init`, `check`, `run` and `report` commands.
- An optional local dashboard, `steadyprompt dashboard`, for browsing past runs.
- Free local models through Ollama, with prompts kept on your computer.
- Terminal, HTML, JSON and Markdown results.
- A GitHub Action that fails a pull request only when a regression is confirmed.
