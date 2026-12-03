"""Load flow_selectors.yaml and turn locator specs into Playwright locators.

A selector key maps to a list of specs tried in order. Spec fields:
  role + name (regex, case-insensitive) | text | label | placeholder | css | testid
Optional: `nth` (int), `within` (another selector key used as scope).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml


class Selectors:
    def __init__(self, data: dict[str, Any]):
        self.data = data
        self.base_url: str = data.get("base_url", "https://labs.google/fx/tools/flow")
        self.keys: dict[str, list[dict]] = data.get("selectors", {})
        self.hard_stop: dict = data.get("hard_stop", {})
        self.options: dict = data.get("options", {})
        self.pacing: dict = data.get("pacing", {})

    @classmethod
    def load(cls, path: Path) -> "Selectors":
        return cls(yaml.safe_load(path.read_text(encoding="utf-8")) or {})

    def has(self, key: str) -> bool:
        return bool(self.keys.get(key))

    def specs(self, key: str) -> list[dict]:
        return self.keys.get(key) or []

    def option(self, group: str, value: str) -> str | None:
        """Map a logical value (e.g. model 'veo-3.1-fast') to its UI label."""
        return (self.options.get(group) or {}).get(value)


def build(scope, spec: dict):
    """Build a Playwright locator from one spec on a Page/Locator scope."""
    if "role" in spec:
        kw = {}
        if "name" in spec:
            kw["name"] = re.compile(spec["name"], re.I)
        loc = scope.get_by_role(spec["role"], **kw)
    elif "text" in spec:
        loc = scope.get_by_text(re.compile(spec["text"], re.I))
    elif "label" in spec:
        loc = scope.get_by_label(re.compile(spec["label"], re.I))
    elif "placeholder" in spec:
        loc = scope.get_by_placeholder(re.compile(spec["placeholder"], re.I))
    elif "testid" in spec:
        loc = scope.get_by_test_id(spec["testid"])
    elif "css" in spec:
        loc = scope.locator(spec["css"])
    else:
        raise ValueError(f"bad selector spec: {spec}")
    if "nth" in spec:
        loc = loc.nth(int(spec["nth"]))
    return loc
