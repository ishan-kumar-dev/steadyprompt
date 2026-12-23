"""Stored runs in the browser. Read-only, and only for this computer."""

import socket
import sqlite3
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote, urlencode

import uvicorn
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, Response
from pydantic import ValidationError
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from steadyprompt import __version__
from steadyprompt.models import Run, RunStatus
from steadyprompt.reporters.html import (
    ENVIRONMENT,
    SCRIPT_HASH,
    dashboard_headline,
    result_row,
    to_html,
)
from steadyprompt.reporters.summary import cost_text, summarise
from steadyprompt.store import RunNotFoundError, Store, StoreError

HOST = "127.0.0.1"
PAGE_SIZE = 50

_HEADERS = {
    "Content-Security-Policy": (
        f"default-src 'none'; style-src 'unsafe-inline'; script-src '{SCRIPT_HASH}'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "Cache-Control": "no-store",  # pages can contain prompts and outputs
    "Cross-Origin-Resource-Policy": "same-origin",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}

Page = Annotated[int, Query(ge=1, le=1_000_000)]


def _render(template: str, status: int = 200, **values: Any) -> HTMLResponse:
    text = ENVIRONMENT.get_template(template).render(version=__version__, **values)
    return HTMLResponse(text, status)


def _problem(status: int, title: str, explanation: str) -> HTMLResponse:
    return _render("problem.html.j2", status, title=title, explanation=explanation)


def _runs_url(suite: str | None, page: int = 1) -> str:
    query: dict[str, str | int] = {} if suite is None else {"suite": suite}
    if page > 1:
        query["page"] = page
    return "/?" + urlencode(query, quote_via=quote, safe="") if query else "/"


def _listed(run: Run) -> dict[str, Any]:
    title, tone, lines = dashboard_headline(run, summarise(run))
    unknown = run.status is RunStatus.RUNNING  # totals are saved at the end
    return {
        "url": f"/runs/{quote(run.id, safe='')}",
        "title": title,
        "tone": tone,
        "line": lines[0],
        "suite": run.suite.name,
        "before_source": run.baseline.source,
        "after_source": run.candidate.source,
        "started": f"{run.started_at:%d %B %Y, %H:%M %Z}",
        "calls": None if unknown else f"{run.calls:,}",
        "cost": None if unknown else cost_text(run.cost_usd).capitalize(),
    }


def create_app(path: Path) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    # A website can point its own name at this computer. Its requests still carry that name.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[HOST, "localhost"])

    @app.middleware("http")
    async def lock_down(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers.update(_HEADERS)
        return response

    @app.exception_handler(HTTPException)
    async def http_problem(_: Request, error: HTTPException) -> HTMLResponse:
        if error.status_code == 404:
            return _problem(404, "Page not found", "There is nothing at this address.")
        return _problem(error.status_code, "Not possible", "The dashboard can only show pages.")

    @app.exception_handler(RequestValidationError)
    async def bad_address(_: Request, error: RequestValidationError) -> HTMLResponse:
        return _problem(400, "Address not understood", "Part of this address is missing or wrong.")

    @app.exception_handler(RunNotFoundError)
    async def no_run(_: Request, error: RunNotFoundError) -> HTMLResponse:
        return _problem(404, "Run not found", "It may belong to another project folder.")

    @app.exception_handler(StoreError)
    async def store_problem(_: Request, error: StoreError) -> HTMLResponse:
        return _problem(500, "Runs could not be opened", f"{error}.")

    @app.exception_handler(sqlite3.Error)
    @app.exception_handler(ValidationError)
    async def unreadable(_: Request, error: Exception) -> HTMLResponse:
        detail = f" ({error})" if isinstance(error, sqlite3.Error) else ""
        return _problem(500, "Runs could not be opened", f"{path} could not be read{detail}.")

    @app.get("/")
    def runs(suite: str | None = None, page: Page = 1) -> HTMLResponse:
        found: tuple[Run, ...] = ()
        suites: tuple[str, ...] = ()
        if path.exists():
            with Store(path, read_only=True) as store:
                suites = store.suites()
                # One extra shows whether there is another page.
                found = store.runs(suite=suite, limit=PAGE_SIZE + 1, offset=(page - 1) * PAGE_SIZE)
        return _render(
            "runs.html.j2",
            folder=str(path.resolve().parent.parent),
            runs=[_listed(run) for run in found[:PAGE_SIZE]],
            any_runs=bool(suites),
            suite=suite,
            suites=[("All suites", _runs_url(None), suite is None)]
            + [(name, _runs_url(name), name == suite) for name in suites],
            page=page,
            newer=_runs_url(suite, page - 1) if page > 1 else None,
            older=_runs_url(suite, page + 1) if len(found) > PAGE_SIZE else None,
        )

    @app.get("/runs/{run_id}")
    def run_detail(run_id: str) -> HTMLResponse:
        if not path.exists():
            raise RunNotFoundError(run_id)
        with Store(path, read_only=True) as store:
            return HTMLResponse(
                to_html(store.get_run(run_id), store.samples(run_id), dashboard=True)
            )

    @app.get("/test")
    def history(suite: str, name: str) -> HTMLResponse:
        found: tuple[Run, ...] = ()
        if path.exists():
            with Store(path, read_only=True) as store:
                found = store.runs(suite=suite, test=name, limit=PAGE_SIZE + 1)
        if not found:
            return _problem(404, "Test not found", "No stored run of this suite has this test.")
        rows = []
        newest = next(case for case in found[0].suite.tests if case.id == name)
        for run in found[:PAGE_SIZE]:
            result = next(r for r in run.results if r.test_id == name)
            case = next(case for case in run.suite.tests if case.id == name)
            rows.append(_listed(run) | result_row(result) | {"edited": case != newest})
        return _render(
            "history.html.j2",
            name=name,
            suite=suite,
            suite_url=_runs_url(suite),
            rows=rows,
            limit=PAGE_SIZE if len(found) > PAGE_SIZE else None,
        )

    return app


def open_socket(port: int) -> socket.socket:
    """Already listening, so a browser opened right after this will be answered."""
    return socket.create_server((HOST, port))


def serve(path: Path, listener: socket.socket) -> None:
    """Runs until interrupted."""
    config = uvicorn.Config(create_app(path), log_level="warning", access_log=False)
    uvicorn.Server(config).run(sockets=[listener])
