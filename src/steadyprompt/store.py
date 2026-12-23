"""Saves runs to a local SQLite file, one sample at a time so nothing finished is lost."""

import sqlite3
from pathlib import Path
from types import TracebackType
from typing import Self

from steadyprompt.models import Run, Sample

SCHEMA_VERSION = 1

_SCHEMA = f"""
BEGIN;
CREATE TABLE runs (id TEXT PRIMARY KEY, started_at TEXT NOT NULL, data TEXT NOT NULL);
CREATE TABLE samples (
    number INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs (id),
    data TEXT NOT NULL
);
CREATE INDEX samples_by_run ON samples (run_id);
PRAGMA user_version = {SCHEMA_VERSION};
COMMIT;
"""


class StoreError(Exception):
    pass


class Store:
    def __init__(self, path: Path, *, store_outputs: bool = True) -> None:
        self._store_outputs = store_outputs
        if not path.parent.exists():
            path.parent.mkdir(parents=True)
            # Outputs can be sensitive, so keep a new folder out of git.
            (path.parent / ".gitignore").write_text("*\n", encoding="utf-8")
        self._connection = sqlite3.connect(path, autocommit=True)
        self._connection.execute("PRAGMA foreign_keys = ON")
        # Saving a sample must be quick, because it holds up other calls. A crash of this program
        # loses nothing; a power cut could lose the last few samples.
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._connection.execute("PRAGMA synchronous = NORMAL")
        version = self._connection.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            self.close()
            raise StoreError(f"{path} was written by a newer version of steadyprompt")
        if version == 0:
            self._connection.executescript(_SCHEMA)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._connection.close()

    def save_run(self, run: Run) -> None:
        """Add a run, or replace its details if it is already stored."""
        self._connection.execute(
            "INSERT INTO runs (id, started_at, data) VALUES (?, ?, ?) "
            "ON CONFLICT (id) DO UPDATE SET data = excluded.data",
            (run.id, run.started_at.isoformat(), run.model_dump_json()),
        )

    def add_sample(self, run_id: str, sample: Sample) -> None:
        if not self._store_outputs:
            # Reasons can quote the output.
            sample = sample.model_copy(update={"output": None, "grader_detail": None})
        self._connection.execute(
            "INSERT INTO samples (run_id, data) VALUES (?, ?)", (run_id, sample.model_dump_json())
        )

    def run_ids(self) -> tuple[str, ...]:
        """Newest first."""
        rows = self._connection.execute("SELECT id FROM runs ORDER BY started_at DESC")
        return tuple(row[0] for row in rows)

    def get_run(self, run_id: str) -> Run:
        row = self._connection.execute("SELECT data FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise StoreError(f"no stored run called {run_id!r}")
        return Run.model_validate_json(row[0])

    def samples(self, run_id: str) -> tuple[Sample, ...]:
        """In the order they were collected."""
        rows = self._connection.execute(
            "SELECT data FROM samples WHERE run_id = ? ORDER BY number", (run_id,)
        )
        return tuple(Sample.model_validate_json(row[0]) for row in rows)
