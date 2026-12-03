"""`motage` command line (spec §5.1). Exit codes: 0 ok, 2 invalid, 3 UI_DRIFT, 4 HARD_STOP, 5 budget."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import typer
import yaml

from . import credits
from . import project as proj
from .flow.errors import FlowError
from .schema import Project

app = typer.Typer(add_completion=False, help="Antigravity + Google Flow video factory")
PROFILE = Path(os.environ.get("MOTAGE_PROFILE", Path.home() / ".motage" / "chrome-profile"))


def emit(data: dict, as_json: bool, human: str = "") -> None:
    if as_json:
        typer.echo(json.dumps(data, ensure_ascii=False, indent=2, default=str))
    else:
        typer.echo(human or yaml.safe_dump(data, allow_unicode=True, sort_keys=False))


def fail(code: int, error: str, as_json: bool, **extra) -> None:
    emit({"ok": False, "error": error, **extra}, as_json, f"ERROR [{error}] {extra.get('message', '')}")
    raise typer.Exit(code)


def _load(pid: str) -> Project:
    try:
        return proj.load(pid, proj.PROJECTS)
    except FileNotFoundError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2)


def _driver(p: Project | None, headless: bool = False):
    from .flow.driver import FlowDriver
    from .flow.selectors import Selectors

    sel = Selectors.load(proj.ROOT / "flow_selectors.yaml")
    debug = (p.dir / "debug") if p else (proj.ROOT / "debug")
    return FlowDriver(sel, PROFILE, debug, headless=headless or bool(os.environ.get("MOTAGE_HEADLESS")),
                      base_url=os.environ.get("MOTAGE_FLOW_URL"), real_keychain=True)


def _flow_guard(fn, p: Project | None, as_json: bool):
    try:
        return fn()
    except FlowError as e:
        extra = {"message": str(e)}
        for attr in ("step", "key", "debug_dir", "reason"):
            if getattr(e, attr, None) is not None:
                extra[attr] = str(getattr(e, attr))
        if p is not None:
            proj.log(p, "flow_error", code=e.code, **extra)
        fail(e.exit_code, e.code, as_json, **extra)
    except credits.BudgetExceeded as e:
        fail(5, "BUDGET_EXCEEDED", as_json, message=str(e))


@app.command()
def inspect(url: Optional[str] = None, wait: int = 8, click: Optional[str] = typer.Option(
        None, help="selector key to click before dumping"), as_json: bool = typer.Option(False, "--json")):
    """Open Flow in the signed-in profile and dump screenshot + aria snapshot for selector calibration."""
    def go():
        with _driver(None) as drv:
            drv.page.goto(url or drv.base_url, wait_until="domcontentloaded")
            time.sleep(wait)
            drv.check_hard_stop()
            if click:
                drv.click(click, "inspect")
                time.sleep(wait)
            return drv.dump("inspect"), drv.page.url
    d, final_url = _flow_guard(go, None, as_json)
    emit({"ok": True, "debug_dir": str(d), "url": final_url}, as_json)


@app.command()
def login():
    """Open a normal Chrome window on the dedicated profile so you can sign in to Google yourself.

    Uses plain Chrome (not automation) because Google rejects sign-in from automated browsers.
    Quit that Chrome window (Cmd+Q) when Flow shows your projects.
    """
    import subprocess

    from .flow.selectors import Selectors

    PROFILE.mkdir(parents=True, exist_ok=True)
    url = os.environ.get("MOTAGE_FLOW_URL") or Selectors.load(proj.ROOT / "flow_selectors.yaml").base_url
    subprocess.run(["open", "-na", "Google Chrome", "--args", f"--user-data-dir={PROFILE}",
                    "--no-first-run", "--no-default-browser-check", url], check=True)
    typer.echo(f"Chrome opened with profile {PROFILE}. Sign in, confirm Flow loads, then quit that window.")


@app.command()
def new(template: str, id: str = typer.Option(..., "--id"), title: str = typer.Option(..., "--title"),
        as_json: bool = typer.Option(False, "--json")):
    """Scaffold projects/<id>/project.yaml from a template."""
    tfile = proj.TEMPLATES / template / "template.yaml"
    if not tfile.exists():
        fail(2, "UNKNOWN_TEMPLATE", as_json, message=f"no template {tfile}")
    d = proj.project_dir(id, proj.PROJECTS)
    if (d / "project.yaml").exists():
        fail(2, "EXISTS", as_json, message=f"{d} already exists")
    t = yaml.safe_load(tfile.read_text(encoding="utf-8"))
    p = Project.model_validate({"id": id, "template": template, "title": title, **t.get("defaults", {}),
                                "shots": t.get("example_shots", []),
                                "characters": t.get("example_characters", [])})
    proj.bind(p, d)
    for sub in ("shots", "refs", "out"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    proj.save(p)
    proj.log(p, "new", template=template)
    emit({"ok": True, "project": str(d / "project.yaml"),
          "prompt_guide": str(proj.TEMPLATES / template / "prompt.md")}, as_json)


@app.command()
def validate(pid: str, as_json: bool = typer.Option(False, "--json")):
    p = _load(pid)
    errs = proj.validate(p)
    est = credits.estimate(p)
    if p.credits_used + est > p.credit_budget:
        errs.append(f"estimated credits {est} + used {p.credits_used} exceed budget {p.credit_budget}")
    data = {"ok": not errs, "errors": errs, "estimated_credits": est, "credits_used": p.credits_used,
            "credit_budget": p.credit_budget}
    emit(data, as_json, "\n".join(errs) if errs else f"OK — est. {est} credits")
    if errs:
        raise typer.Exit(2)


@app.command()
def status(pid: str, as_json: bool = typer.Option(False, "--json")):
    p = _load(pid)
    rows = [{"shot": s.id, "state": s.state, "mode": s.mode, "takes": len(s.takes),
             "selected": None if s.selected is None else s.selected + 1, "attempts": s.attempts} for s in p.shots]
    data = {"id": p.id, "credits_used": p.credits_used, "credit_budget": p.credit_budget,
            "flow_project_url": p.flow_project_url, "shots": rows}
    human = "\n".join(f"{r['shot']:<6} {r['state']:<12} {r['mode']:<12} takes={r['takes']} sel={r['selected']}"
                      for r in rows) + f"\ncredits {p.credits_used}/{p.credit_budget}"
    emit(data, as_json, human)


@app.command()
def refs(pid: str, as_json: bool = typer.Option(False, "--json")):
    """Generate missing character/product reference sheets in Flow."""
    from . import queue

    p = _load(pid)

    def go():
        with _driver(p) as drv:
            return queue.make_refs(p, drv)
    made = _flow_guard(go, p, as_json)
    emit({"ok": True, "generated": made}, as_json)


@app.command()
def run(pid: str, shots: Optional[str] = typer.Option(None, help="comma-separated shot ids"),
        final: bool = typer.Option(False, help="use the quality model"),
        max_inflight: int = 2, timeout: int = 420, as_json: bool = typer.Option(False, "--json")):
    """Submit planned shots to Flow, wait, and download takes. Safe to re-run."""
    from . import queue

    p = _load(pid)
    errs = [e for e in proj.validate(p) if "missing ref" in e or "chain_from" in e]
    if errs:
        fail(2, "INVALID", as_json, message="; ".join(errs))
    only = shots.split(",") if shots else None

    def go():
        with _driver(p) as drv:
            return queue.run(p, drv, only, final, max_inflight, timeout)
    summary = _flow_guard(go, p, as_json)
    emit({"ok": True, **summary}, as_json)


@app.command()
def frames(pid: str, shots: Optional[str] = None, n: int = 4, as_json: bool = typer.Option(False, "--json")):
    """Extract review frames for generated shots."""
    from . import review

    p = _load(pid)
    emit({"ok": True, "frames": review.extract_frames(p, shots.split(",") if shots else None, n)}, as_json)


@app.command()
def score(pid: str, shot: str, scores: str = typer.Option(..., help="e.g. 6,8 for the latest takes"),
          prompt: Optional[str] = typer.Option(None, help="rewritten prompt if retrying"),
          notes: str = "", as_json: bool = typer.Option(False, "--json")):
    """Record review scores; selects best take ≥7 or requeues with a new prompt."""
    from . import review

    p = _load(pid)
    result = review.apply_scores(p, shot, [float(x) for x in scores.split(",")], prompt, notes)
    emit({"ok": True, "shot": shot, "result": result}, as_json)


@app.command()
def select(pid: str, shot: str, take: int, as_json: bool = typer.Option(False, "--json")):
    from . import review

    p = _load(pid)
    review.select(p, shot, take)
    emit({"ok": True, "shot": shot, "selected": take}, as_json)


@app.command()
def retry(pid: str, shot: str, prompt: Optional[str] = None, as_json: bool = typer.Option(False, "--json")):
    from . import review

    p = _load(pid)
    emit({"ok": True, "shot": shot, "state": review.retry(p, shot, prompt)}, as_json)


@app.command()
def render(pid: str, ratios: Optional[str] = None, as_json: bool = typer.Option(False, "--json")):
    """Post-produce selected shots into out/<id>_<ratio>.mp4."""
    from .ffutil import RenderError
    from .render.compose import render_project

    p = _load(pid)
    try:
        outs = render_project(p, ratios.split(",") if ratios else None)
    except (RenderError, ValueError) as e:
        fail(1, "RENDER_FAILED", as_json, message=str(e))
    for s in p.shots:
        if s.state == "selected":
            proj.transition(p, s.id, "rendered")
    emit({"ok": True, "outputs": [str(o) for o in outs]}, as_json)


def main() -> None:  # pragma: no cover
    sys.exit(app())
