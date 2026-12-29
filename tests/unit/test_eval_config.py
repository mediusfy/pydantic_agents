"""promptfooconfig.yaml matches the registry, and scripts/eval_config.py filters it the way make eval needs."""

from pathlib import Path

import pytest
import yaml

from pydantic_agents.agents.registration import register_all_agents
from pydantic_agents.core.registry import registry
from scripts.eval_config import filter_config, main

CONFIG = Path(__file__).resolve().parents[2] / "promptfooconfig.yaml"


@pytest.fixture(scope="module")
def config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_every_test_names_providers_that_exist(config: dict) -> None:
    labels = {p["label"] for p in config["providers"]}
    for test in config["tests"]:
        missing = set(test.get("providers", [])) - labels
        assert not missing, f"{test['description']!r} names providers with no entry: {sorted(missing)}"


def test_every_registered_agent_has_a_provider_and_a_case(config: dict) -> None:
    register_all_agents()
    providers = {p["config"]["agent"] for p in config["providers"]}
    with_cases = {name for t in config["tests"] for name in t.get("providers", [])}
    agents = set(registry.list_agents())
    assert agents <= providers, f"agents without a provider: {sorted(agents - providers)}"
    assert agents <= with_cases, f"agents without an eval case: {sorted(agents - with_cases)}"


def test_the_planner_case_lists_exactly_the_capabilities_a_plan_may_use(config: dict) -> None:
    import re

    from pydantic_agents.core.planning import PLANNER_CAPABILITIES

    register_all_agents()
    case = next(t for t in config["tests"] if t.get("providers") == ["planner"])
    script = next(a["value"] for a in case["assert"] if a["type"] == "javascript")
    listed = set(re.findall(r'"([a-z_.]+)"', script.split("]);")[0]))
    expected = {cap for cap, _owners in registry.capabilities()} - PLANNER_CAPABILITIES
    assert listed == expected


def test_a_provider_timeout_outlasts_its_agent_timeout(config: dict) -> None:
    """promptfoo's worker limit (ms) must exceed the agent's own limit (s), or a slow run is killed silently."""
    for p in config["providers"]:
        cfg = p["config"]
        if "timeout_seconds" in cfg:
            assert cfg.get("timeout", 0) > cfg["timeout_seconds"] * 1000, p["label"]


def test_filter_keeps_matching_providers_and_trims_shared_tests(config: dict) -> None:
    filtered = filter_config(config, "review")
    assert [p["label"] for p in filtered["providers"]] == ["review"]
    assert filtered["tests"], "review has cases"
    assert all(t["providers"] == ["review"] for t in filtered["tests"])
    assert filtered["defaultTest"] == config["defaultTest"]


def test_filter_is_anchored_and_takes_alternatives(config: dict) -> None:
    labels = [p["label"] for p in filter_config(config, "review|security")["providers"]]
    assert labels == ["review", "security"]
    # "test" must not match test_eng, nor "eng" a substring of it.
    with pytest.raises(ValueError, match="no provider label matches"):
        filter_config(config, "eng")


def test_a_test_without_providers_is_kept() -> None:
    cfg = {"providers": [{"label": "a"}, {"label": "b"}], "tests": [{"description": "all"}, {"providers": ["b"]}]}
    assert filter_config(cfg, "a")["tests"] == [{"description": "all"}]


def test_a_provider_without_a_label_is_skipped() -> None:
    cfg = {"providers": [{"id": "x"}, {"label": "a"}], "tests": []}
    assert filter_config(cfg, ".*")["providers"] == [{"label": "a"}]


def test_empty_sections_are_handled() -> None:
    assert filter_config({"providers": [{"label": "a"}], "tests": None}, "a")["tests"] == []
    with pytest.raises(ValueError):
        filter_config({"providers": None}, "a")


def test_main_writes_the_filtered_config(tmp_path: Path) -> None:
    target = tmp_path / "out.yaml"
    assert main(["eval_config.py", "docs", str(CONFIG), str(target)]) == 0
    written = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert [p["label"] for p in written["providers"]] == ["docs"]
    assert main(["eval_config.py", "nope", str(CONFIG), str(target)]) == 1
    assert main(["eval_config.py", "[", str(CONFIG), str(target)]) == 1
    assert main(["eval_config.py", "docs", str(tmp_path / "missing.yaml"), str(target)]) == 1
    (tmp_path / "empty.yaml").write_text("")
    assert main(["eval_config.py", "docs", str(tmp_path / "empty.yaml"), str(target)]) == 1
    assert main(["eval_config.py"]) == 2
