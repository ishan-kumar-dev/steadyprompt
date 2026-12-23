import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from steadyprompt import cli
from steadyprompt.dashboard import app


def run(*arguments: str) -> Result:
    return CliRunner().invoke(cli.app, ["dashboard", *arguments], env={"COLUMNS": "200"})


def free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as listener:
        return int(listener.getsockname()[1])


def test_only_this_computer_can_connect() -> None:
    with app.open_socket(0) as listener:
        assert listener.getsockname()[0] == "127.0.0.1"


@pytest.mark.parametrize("package", ["fastapi", "uvicorn"])
def test_a_missing_extra_gives_an_install_hint(
    package: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(sys.modules, "steadyprompt.dashboard.app")
    monkeypatch.setitem(sys.modules, package, None)
    result = run()
    assert result.exit_code == 2
    assert "steadyprompt[dashboard]" in result.output


def test_a_busy_port_is_explained() -> None:
    with app.open_socket(0) as listener:
        port = listener.getsockname()[1]
        result = run("--port", str(port), "--no-open")
    assert result.exit_code == 2
    assert f"port {port}" in result.output
    assert "--port" in result.output


@pytest.mark.parametrize("opens", [True, False])
def test_the_browser_opens_unless_told_not_to(opens: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))

    def interrupted(path: Path, listener: socket.socket) -> None:
        listener.close()
        raise KeyboardInterrupt

    monkeypatch.setattr(app, "serve", interrupted)
    port = free_port()
    result = run("--port", str(port), *([] if opens else ["--no-open"]))
    # 1 would mean "regression confirmed".
    assert result.exit_code == 0, result.output
    assert f"http://127.0.0.1:{port}" in result.output
    assert opened == ([f"http://127.0.0.1:{port}"] if opens else [])


def test_the_command_serves_pages(tmp_path: Path) -> None:
    port = free_port()
    code = "from steadyprompt.cli import main; main()"
    server = subprocess.Popen(  # noqa: S603 - our own command
        [sys.executable, "-c", code, "dashboard", "--no-open", "--port", str(port)],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as reply:  # noqa: S310
                    assert "No runs yet" in reply.read().decode()
                break
            except urllib.error.URLError:
                assert server.poll() is None, "the server stopped"
                assert time.monotonic() < deadline, "the server never answered"
                time.sleep(0.1)
    finally:
        server.kill()
        server.communicate()
