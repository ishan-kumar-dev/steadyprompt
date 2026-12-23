"""Machine-readable results."""

import json

from steadyprompt.models import Run
from steadyprompt.reporters.summary import summarise

SCHEMA_VERSION = 1


def to_json(run: Run | None) -> str:
    """The run as JSON. None means the prompt was unchanged, so nothing was run."""
    document = {
        "schema_version": SCHEMA_VERSION,
        "outcome": summarise(run).outcome.value if run else "unchanged",
        "run": run.model_dump(mode="json") if run else None,
    }
    return json.dumps(document, indent=2)
