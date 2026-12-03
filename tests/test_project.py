import json

import pytest
from typer.testing import CliRunner

from motage import credits
from motage import project as proj
from motage.schema import Character, Shot


def test_transition_ok_and_logged(tmp_project):
    p = tmp_project(shots=[Shot(id="s01", prompt="a cat")])
    proj.transition(p, "s01", "submitted", "test")
    assert p.shot("s01").state == "submitted"
    rec = json.loads((p.dir / "log.jsonl").read_text().splitlines()[-1])
    assert rec["shot"] == "s01" and rec["to"] == "submitted"
    assert proj.load("t1", root=p.dir.parent).shot("s01").state == "submitted"


def test_illegal_transition(tmp_project):
    p = tmp_project(shots=[Shot(id="s01", prompt="a cat")])
    with pytest.raises(ValueError):
        proj.transition(p, "s01", "selected")


def test_validate_missing_ref(tmp_project):
    p = tmp_project(
        characters=[Character(id="hero", description="x", refs=["refs/hero.png"])],
        shots=[Shot(id="s01", prompt="hero walks", mode="ingredients", refs=["hero"])],
    )
    errs = proj.validate(p)
    assert any("refs/hero.png" in e for e in errs)


def test_validate_cli_exit_2(tmp_project, monkeypatch):
    from motage import cli

    p = tmp_project(shots=[Shot(id="s01", prompt="x", mode="ingredients", refs=["refs/nope.png"])])
    monkeypatch.setattr(proj, "PROJECTS", p.dir.parent)
    res = CliRunner().invoke(cli.app, ["validate", "t1"])
    assert res.exit_code == 2
    assert "refs/nope.png" in res.output


def test_chain_from_must_be_earlier(tmp_project):
    p = tmp_project(shots=[Shot(id="s01", prompt="x", mode="frames", chain_from="s02"),
                           Shot(id="s02", prompt="y")])
    assert any("chain_from" in e for e in proj.validate(p))


def test_budget_boundary(tmp_project):
    p = tmp_project(credit_budget=300, credits_used=280)
    credits.check(p, 20)  # exactly reaches budget: allowed
    p.credits_used = 300
    with pytest.raises(credits.BudgetExceeded):
        credits.check(p, 20)


def test_estimate_skips_done(tmp_project):
    p = tmp_project(shots=[Shot(id="a", prompt="x"), Shot(id="b", prompt="y", state="selected")])
    assert credits.estimate(p) == credits.cost_of(p.models.draft, "text", 2)
