"""Write a promptfoo config holding only some agents' providers and cases, for ``make eval AGENT=...``.

promptfoo's own ``--filter-providers`` keeps every test and then rejects the run, because a test's ``providers:``
names a provider the filter dropped ("references provider review which does not exist", promptfoo 0.128). This
keeps the matching providers, the tests that name at least one of them (trimmed to those), and everything else
as it is.

Usage: ``eval_config.py AGENT_REGEX [SOURCE] [TARGET]``. The regex is anchored, so ``review|security`` matches
exactly those labels. TARGET defaults to ``.promptfoo-filtered.yaml`` next to SOURCE, so ``file://`` paths resolve.
"""

import re
import sys
from pathlib import Path
from typing import Any

import yaml

DEFAULT_SOURCE = "promptfooconfig.yaml"
DEFAULT_TARGET = ".promptfoo-filtered.yaml"


def filter_config(config: dict[str, Any], agent_regex: str) -> dict[str, Any]:
    """The config with only the providers whose label matches ``agent_regex`` and the tests that use them."""
    pattern = re.compile(f"^(?:{agent_regex})$")
    all_providers = config.get("providers") or []
    providers = [p for p in all_providers if "label" in p and pattern.match(str(p["label"]))]
    labels = {p["label"] for p in providers}
    if not labels:
        known = ", ".join(str(p.get("label")) for p in all_providers)
        raise ValueError(f"no provider label matches {agent_regex!r}; labels: {known}")
    tests = []
    for test in config.get("tests") or []:
        named = test.get("providers")
        if named is None:  # a test without providers: runs against every provider, so against these
            tests.append(test)
            continue
        kept = [n for n in named if n in labels]
        if kept:
            tests.append({**test, "providers": kept})
    return {**config, "providers": providers, "tests": tests}


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    source = Path(argv[2] if len(argv) > 2 else DEFAULT_SOURCE)
    target = Path(argv[3]) if len(argv) > 3 else source.parent / DEFAULT_TARGET
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{source} is not a promptfoo config (a YAML mapping)")
        filtered = filter_config(raw, argv[1])
    except (OSError, yaml.YAMLError, ValueError, re.error) as e:
        print(f"eval_config: {e}", file=sys.stderr)
        return 1
    target.write_text(yaml.safe_dump(filtered, sort_keys=False, allow_unicode=True, width=120), encoding="utf-8")
    print(f"{target}: {len(filtered['providers'])} providers, {len(filtered['tests'])} tests")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
