from pathlib import Path

import pytest

from steadyprompt.config import ConfigError, load_config

VALID = """
name: support
baseline: {ref: main}
prompt: prompts/triage.yaml
budget: {max_calls: 1500}
tests:
  - id: refund
    vars: {message: I was charged twice}
    grade:
      - {type: json_field, path: category, equals: billing}
"""


def write(folder: Path, text: str) -> Path:
    path = folder / "suite.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_valid_suite_loads(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, VALID))
    assert config.suite.name == "support"
    assert config.suite.max_calls == 1500
    assert config.suite.margin == 0.30
    test = config.suite.tests[0]
    assert test.variables == {"message": "I was charged twice"}
    assert test.graders[0].type == "json_field"
    assert test.graders[0].options == {"path": "category", "equals": "billing"}
    assert config.prompt_path == tmp_path / "prompts" / "triage.yaml"
    assert config.baseline_ref == "main"


def test_baseline_defaults_to_main(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, VALID.replace("baseline: {ref: main}\n", "")))
    assert config.baseline_ref == "main"


def test_baseline_can_be_a_file(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, VALID.replace("{ref: main}", "{path: old.yaml}")))
    assert config.baseline_path == tmp_path / "old.yaml"
    assert config.baseline_ref is None


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        ("name: support", "name: ''", "name"),
        ("max_calls: 1500", "max_calls: 0", "budget.max_calls"),
        ("max_calls: 1500", "max_cals: 9", "budget.max_cals"),
        ("type: json_field", "type: telepathy", "tests.0.grade.0"),
        ("path: category", "wrong: category", "tests.0.grade.0"),
        ("id: refund", "name: refund", "tests.0.id"),
        ("{ref: main}", "{ref: main, path: x}", "baseline"),
        ("prompt: prompts/triage.yaml", "", "prompt"),
    ],
)
def test_errors_name_the_file_and_field(tmp_path: Path, old: str, new: str, field: str) -> None:
    path = write(tmp_path, VALID.replace(old, new))
    with pytest.raises(ConfigError) as error:
        load_config(path)
    assert "suite.yaml" in str(error.value)
    assert field in str(error.value)


@pytest.mark.parametrize("text", ["tests: [", "just text", ""])
def test_malformed_files_are_reported(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError, match=r"suite\.yaml"):
        load_config(write(tmp_path, text))


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "suite.yaml")


def test_a_mistyped_rule_is_explained_plainly(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as error:
        load_config(write(tmp_path, VALID.replace("type: json_field", "type: regexx")))
    message = str(error.value)
    assert "unknown rule 'regexx'" in message
    assert "json_field" in message
    assert "Input tag" not in message
    assert "Value error" not in message
