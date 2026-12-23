"""The steadyprompt command."""

import asyncio
import os
import sys
import traceback
import webbrowser
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from enum import IntEnum
from importlib.resources import files
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.text import Text

from steadyprompt import __version__
from steadyprompt.config import Config, ConfigError, load_config
from steadyprompt.models import PromptVersion, Run, Sample, Suite
from steadyprompt.providers.base import Provider
from steadyprompt.providers.prices import DEFAULT_MAX_TOKENS, LOCAL_PREFIX, cost_ceiling
from steadyprompt.providers.router import RoutingProvider
from steadyprompt.reporters.json import to_json
from steadyprompt.reporters.markdown import to_markdown
from steadyprompt.reporters.summary import Outcome, cost_text, summarise
from steadyprompt.reporters.terminal import clean, print_examples, print_run, symbols
from steadyprompt.runner import Progress, build_request, run_comparison
from steadyprompt.stats.policy import budget_detection, plan_comparison, typical_calls
from steadyprompt.store import Store, StoreError
from steadyprompt.versions import resolve_versions

DEFAULT_SUITE = Path("steadyprompt.yaml")
STORE_PATH = Path(".steadyprompt") / "runs.db"
# Differences in detection smaller than this are not worth a warning.
_DETECTION_TOLERANCE = 0.03


class Exit(IntEnum):
    OK = 0
    REGRESSED = 1
    USAGE = 2
    INCONCLUSIVE = 3
    NOT_COMPLETED = 4


app = typer.Typer(
    help="Find out whether a prompt change made things worse, or just varied by chance.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)

SuiteArgument = Annotated[Path, typer.Argument(help="The suite file.")]
BaselineOption = Annotated[
    str | None, typer.Option(help="Git branch, tag or commit to compare with.")
]
BudgetOption = Annotated[int | None, typer.Option(min=1, help="The most calls to make.")]
HtmlOption = Annotated[str | None, typer.Option("--html", help="Write an HTML report here.")]
MarkdownOption = Annotated[
    str | None, typer.Option("--markdown", help="Write a Markdown summary here.")
]
JsonOption = Annotated[str | None, typer.Option("--json", help="Write JSON here. - for stdout.")]


def make_provider() -> Provider:
    return RoutingProvider()


def _console(*, stderr: bool = False) -> Console:
    return Console(stderr=stderr, highlight=False, markup=False, emoji=False)


def _fail(message: str) -> NoReturn:
    console = _console(stderr=True)
    console.print(Text(f"Error: {clean(message, console)}"), soft_wrap=True)
    raise typer.Exit(Exit.USAGE)


def _load(
    path: Path, baseline: str | None, budget: int | None
) -> tuple[Suite, PromptVersion, PromptVersion]:
    try:
        config: Config = load_config(path)
        versions = resolve_versions(config, baseline)
    except ConfigError as error:
        _fail(str(error))
    suite = config.suite
    if budget is not None:
        suite = suite.model_copy(update={"max_calls": budget})
    return suite, *versions


def _write_file(target: str, text: str) -> None:
    try:
        Path(target).write_text(text, encoding="utf-8", errors="replace", newline="\n")
    except OSError as error:
        _fail(f"cannot write {target}: {error}")


def _write_json(run: Run | None, target: str | None) -> None:
    if target == "-":
        typer.echo(to_json(run))
    elif target is not None:
        _write_file(target, to_json(run) + "\n")


def _write_markdown(run: Run | None, target: str | None) -> None:
    if target is not None:
        _write_file(target, to_markdown(run))


def _write_html(run: Run, samples: Iterable[Sample], target: str | None, console: Console) -> None:
    if target is None:
        return
    # Imported here because most commands do not need the template engine.
    from steadyprompt.reporters.html import to_html

    _write_file(target, to_html(run, samples))
    console.print(Text(f"  HTML report: {clean(target, console)}"), soft_wrap=True)


def _check_folders(*targets: str | None) -> None:
    """Catches a mistyped folder before any money is spent."""
    for target in targets:
        if target not in (None, "-") and not Path(target).parent.is_dir():
            _fail(f"cannot write {target}: the folder does not exist")


def _past_cost_per_call(model: str) -> float | None:
    """Average cost of a call in the latest stored run that used this model."""
    if not STORE_PATH.exists():
        return None
    with Store(STORE_PATH) as store:
        for run_id in store.run_ids():
            run = store.get_run(run_id)
            if run.candidate.model == model and run.calls and run.cost_usd:
                return run.cost_usd / run.calls
    return None


def print_estimate(
    suite: Suite, baseline: PromptVersion, candidate: PromptVersion, console: Console
) -> None:
    """How many calls a run needs, what it could cost, and whether the budget is enough."""
    count = len(suite.tests)
    plan = plan_comparison(count, suite.margin, suite.alpha, suite.beta)
    full = 2 * count * plan.design.looks[-1]
    most = min(full, suite.max_calls or full)
    usual = min(typical_calls(plan, count), most)
    arrow = symbols(console).arrow
    noun = "test" if count == 1 else "tests"

    def say(text: str, style: str = "") -> None:
        console.print(Text(clean(text, console), style=style))

    say(f"{suite.name}: {count} {noun}, {baseline.source} {arrow} {candidate.source}", "bold")
    past = _past_cost_per_call(candidate.model)
    expected = f", {cost_text(past * usual)} at the last run's prices" if past else ""
    say(f"Usually about {usual:,} calls{expected}.")

    ceilings = [
        cost_ceiling(build_request(version, case))
        for version in (baseline, candidate)
        for case in suite.tests
    ]
    known = [c for c in ceilings if c is not None]
    if all(v.model.startswith(LOCAL_PREFIX) for v in (baseline, candidate)):
        cost = ", free, because the model runs on this computer"
    elif len(known) == len(ceilings):
        limit = max(v.settings.get("max_tokens", DEFAULT_MAX_TOKENS) for v in (baseline, candidate))
        cost = f", {cost_text(max(known) * most)} if every reply used all {limit:,} tokens"
    else:
        cost = ", cost unknown for this model or these settings"
    say(f"At most {most:,} calls{cost}.")

    if most < full:
        detection = budget_detection(plan, count, suite.margin, most)
        if detection < plan.detection - _DETECTION_TOLERANCE:
            drop = f"{suite.margin * 100:.0f}-point drop"
            say(
                f"Warning: with this budget, a {drop} in one test would be caught about "
                f"{detection:.0%} of the time, compared with {plan.detection:.0%} without a limit.",
                "yellow",
            )


@contextmanager
def _progress(console: Console) -> Iterator[list[Progress]]:
    """Collects progress reports and shows them: one live line, or plain lines in a log."""
    dot = symbols(console).dot

    def line(p: Progress) -> str:
        return (
            f"{p.decided} of {p.tests} tests decided {dot} {p.calls:,} calls "
            f"{dot} {cost_text(p.cost_usd)}"
        )

    if console.is_terminal and not os.environ.get("CI"):
        spinner = "line" if console.encoding.lower() not in ("utf-8", "utf8") else "dots"
        with console.status(Text("Starting"), spinner=spinner) as status:

            class Live(list[Progress]):
                def append(self, item: Progress) -> None:
                    status.update(Text(line(item)))

            yield Live()
    else:

        class Log(list[Progress]):
            decided = 0

            def append(self, item: Progress) -> None:
                if item.decided != self.decided:
                    self.decided = item.decided
                    console.print(Text(line(item)))

        yield Log()


@app.command()
def run(
    suite_path: SuiteArgument = DEFAULT_SUITE,
    baseline: BaselineOption = None,
    budget: BudgetOption = None,
    html_target: HtmlOption = None,
    json_target: JsonOption = None,
    markdown_target: MarkdownOption = None,
    fail_on_inconclusive: Annotated[
        bool, typer.Option("--fail-on-inconclusive", help="Exit with 3 if any test is unclear.")
    ] = False,
    force: Annotated[
        bool, typer.Option("--force", help="Run even if the prompt has not changed.")
    ] = False,
    store_outputs: Annotated[
        bool, typer.Option("--store-outputs/--no-store-outputs", help="Keep model outputs.")
    ] = True,
    concurrency: Annotated[int, typer.Option(min=1, max=100, help="Calls at the same time.")] = 8,
) -> None:
    """Compare the changed prompt with the approved one."""
    console = _console(stderr=json_target == "-")
    _check_folders(html_target, json_target, markdown_target)
    suite, approved, changed = _load(suite_path, baseline, budget)
    if approved.content_hash == changed.content_hash and not force:
        text = f"Nothing has changed since {approved.source}, so no calls were made."
        console.print(Text(clean(text, console)))
        if html_target is not None:
            console.print(Text("There is nothing to compare, so no HTML report was written."))
        _write_json(None, json_target)
        _write_markdown(None, markdown_target)
        return
    print_estimate(suite, approved, changed, console)
    console.print()
    try:
        with Store(STORE_PATH, store_outputs=store_outputs) as store:
            with _progress(console) as reports:
                finished = asyncio.run(
                    run_comparison(
                        suite,
                        approved,
                        changed,
                        make_provider(),
                        store=store,
                        concurrency=concurrency,
                        on_progress=reports.append,
                    )
                )
            samples = store.samples(finished.id)
    except StoreError as error:
        _fail(str(error))
    except KeyboardInterrupt:
        console.print(Text("Stopped. Finished calls were saved: steadyprompt report"))
        raise typer.Exit(Exit.NOT_COMPLETED) from None
    console.print()
    print_run(finished, console)
    _write_html(finished, samples, html_target, console)
    _write_json(finished, json_target)
    _write_markdown(finished, markdown_target)
    code = {
        Outcome.CLEAR: Exit.OK,
        Outcome.REGRESSED: Exit.REGRESSED,
        Outcome.UNCLEAR: Exit.INCONCLUSIVE if fail_on_inconclusive else Exit.OK,
    }.get(summarise(finished).outcome, Exit.NOT_COMPLETED)
    raise typer.Exit(code)


@app.command()
def check(
    suite_path: SuiteArgument = DEFAULT_SUITE,
    baseline: BaselineOption = None,
    budget: BudgetOption = None,
) -> None:
    """Check the suite and estimate the cost, without calling a model."""
    console = _console()
    suite, approved, changed = _load(suite_path, baseline, budget)
    print_estimate(suite, approved, changed, console)
    if approved.content_hash == changed.content_hash:
        console.print(Text("The prompt has not changed, so a run would make no calls."))


@app.command()
def report(
    run_id: Annotated[str | None, typer.Argument(help="Defaults to the latest run.")] = None,
    html_target: HtmlOption = None,
    json_target: JsonOption = None,
    markdown_target: MarkdownOption = None,
) -> None:
    """Show a stored run again, with examples of failing outputs."""
    console = _console(stderr=json_target == "-")
    if not STORE_PATH.exists():
        _fail("no runs are stored in this folder yet. Start with: steadyprompt run")
    try:
        with Store(STORE_PATH) as store:
            ids = store.run_ids()
            if run_id is None and not ids:
                _fail("no runs are stored in this folder yet. Start with: steadyprompt run")
            stored = store.get_run(run_id or ids[0])
            samples = store.samples(stored.id)
    except StoreError as error:
        _fail(str(error))
    print_run(stored, console, suggest_report=False)
    print_examples(stored, samples, console)
    _write_html(stored, samples, html_target, console)
    _write_json(stored, json_target)
    _write_markdown(stored, markdown_target)


@app.command()
def dashboard(
    port: Annotated[int, typer.Option(min=1, max=65535, help="Where to serve it.")] = 8340,
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="Open it in your browser.")
    ] = True,
) -> None:
    """Browse stored runs in your browser. Only this computer can open it."""
    try:
        from steadyprompt.dashboard.app import open_socket, serve
    except ModuleNotFoundError as error:
        if error.name not in ("fastapi", "uvicorn"):
            raise
        _fail('the dashboard is an optional extra. Install "steadyprompt[dashboard]" to add it')
    try:
        listener = open_socket(port)
    except OSError as error:
        _fail(f"cannot use port {port}: {error.strerror}. Choose another with --port")
    address = f"http://127.0.0.1:{port}"
    _console().print(f"Dashboard: {address}\nPress Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(address)
    with suppress(KeyboardInterrupt), listener:
        serve(STORE_PATH, listener)


@app.command()
def init(
    folder: Annotated[Path, typer.Argument(help="Where to create the files.")] = Path("."),
) -> None:
    """Create a small example suite."""
    console = _console()
    templates = files("steadyprompt") / "templates"
    names = ("steadyprompt.yaml", "prompts/triage.approved.yaml", "prompts/triage.yaml")
    existing = [name for name in names if (folder / name).exists()]
    if existing:
        _fail(f"{', '.join(existing)} already exists, so nothing was created")
    try:
        for name in names:
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text((templates / name).read_text(encoding="utf-8"), encoding="utf-8")
        ignore = folder / ".gitignore"
        lines = ignore.read_text(encoding="utf-8").splitlines() if ignore.exists() else []
        if ".steadyprompt/" not in lines:
            ignore.write_text("\n".join([*lines, ".steadyprompt/", ""]), encoding="utf-8")
    except OSError as error:
        _fail(f"cannot create the example: {error}")
    for name in names:
        console.print(Text(f"Created {name}"))
    where = "" if folder == Path(".") else f" in {folder}"
    console.print(Text(f"Next{where}: steadyprompt check, then steadyprompt run"), soft_wrap=True)


def _version(show: bool) -> None:
    if show:
        typer.echo(f"steadyprompt {__version__}")
        raise typer.Exit


@app.callback()
def _main(
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    pass


def main(arguments: list[str] | None = None) -> None:
    # Windows pipes often use an old encoding; UTF-8 lets redirected output keep its symbols.
    for stream in (sys.stdout, sys.stderr):
        if not stream.isatty() and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        app(arguments)
    except Exception:
        # Python would exit with 1, which means "regression confirmed" here.
        traceback.print_exc()
        sys.exit(Exit.NOT_COMPLETED)
