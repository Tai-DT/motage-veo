"""Flow credit accounting (spec §5.4)."""
from __future__ import annotations

from pathlib import Path

import yaml

from .schema import Project

DONE = {"selected", "rendered"}


class BudgetExceeded(RuntimeError):
    pass


def _costs(path: Path | None = None) -> dict:
    from .project import ROOT

    f = path or ROOT / "costs.yaml"
    if f.exists():
        return yaml.safe_load(f.read_text()) or {}
    return {
        "video": {
            "veo-3.1-lite": 5,
            "veo-3.1-fast": 10,
            "omni-1.2-flash": 24,
            "veo-3.1-quality": 100,
        },
        "image": {"default": 0},
    }


def cost_of(model: str, mode: str, takes: int, costs: dict | None = None) -> int:
    c = costs or _costs()
    table = c.get("image" if mode == "image" else "video", {})
    per = table.get(model, table.get("default", 0))
    return int(per) * takes


def estimate(p: Project, costs: dict | None = None) -> int:
    return sum(
        cost_of(p.models.draft, s.mode, p.takes_per_shot, costs) for s in p.shots if s.state not in DONE
    )


def check(p: Project, cost: int) -> None:
    if p.credits_used + cost > p.credit_budget:
        raise BudgetExceeded(
            f"budget exceeded: used {p.credits_used} + next {cost} > budget {p.credit_budget}"
        )
