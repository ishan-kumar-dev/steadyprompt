from importlib.metadata import version

import steadyprompt


def test_version_matches_installed_metadata() -> None:
    assert steadyprompt.__version__ == version("steadyprompt")
