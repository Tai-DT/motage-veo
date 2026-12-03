"""Project persistence, state machine and validation."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import yaml

from .schema import Project

ROOT = Path(os.environ.get("MOTAGE_HOME", Path.cwd()))
PROJECTS = ROOT / "projects"
TEMPLATES = ROOT / "templates"
ASSETS = ROOT / "assets"

ALLOWED: dict[str, set[str]] = {
    "planned": {"submitted", "needs_human"},
    "submitted": {"generated", "planned", "needs_human"},
    "generated": {"selected", "planned", "needs_human"},
    "selected": {"rendered", "planned", "generated"},
    "rendered": {"selected", "planned"},
    "needs_human": {"planned", "selected"},
}


def project_dir(pid: str, root: Path | None = None) -> Path:
    return (root or PROJECTS) / pid


def load(pid: str, root: Path | None = None) -> Project:
    d = project_dir(pid, root)
    f = d / "project.yaml"
    if not f.exists():
        raise FileNotFoundError(f"project not found: {f}")
    p = Project.model_validate(yaml.safe_load(f.read_text(encoding="utf-8")))
    p._dir = d
    return p


def bind(p: Project, d: Path) -> Project:
    p._dir = d
    return p


def save(p: Project) -> None:
    p.dir.mkdir(parents=True, exist_ok=True)
    data = p.model_dump(mode="json", exclude_none=False)
    tmp = p.dir / "project.yaml.tmp"
    tmp.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    tmp.replace(p.dir / "project.yaml")


def log(p: Project, event: str, **detail) -> None:
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **detail}
    with (p.dir / "log.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def transition(p: Project, shot_id: str, to: str, detail: str = "") -> None:
    s = p.shot(shot_id)
    if to not in ALLOWED[s.state]:
        raise ValueError(f"illegal transition for {shot_id}: {s.state} -> {to}")
    frm, s.state = s.state, to
    log(p, "transition", shot=shot_id, frm=frm, to=to, detail=detail)
    save(p)


def ref_paths(p: Project, refs: list[str]) -> list[Path]:
    """Resolve shot refs (character ids or relative file paths) to image files."""
    out: list[Path] = []
    for r in refs:
        c = p.character(r)
        if c is not None:
            out += [p.dir / x for x in c.refs]
        else:
            out.append(p.dir / r)
    return out


def validate(p: Project) -> list[str]:
    errors: list[str] = []
    ids = [s.id for s in p.shots]
    if len(ids) != len(set(ids)):
        errors.append("duplicate shot ids")
    if not p.shots:
        errors.append("project has no shots")
    seen: set[str] = set()
    for s in p.shots:
        if s.mode == "ingredients" and not s.refs:
            errors.append(f"{s.id}: ingredients mode needs refs")
        for r in s.refs:
            c = p.character(r)
            if c is not None and not c.refs:
                errors.append(f"{s.id}: missing ref images for character '{r}' (run `motage refs`)")
        for f in ref_paths(p, s.refs):
            if not f.exists():
                errors.append(f"{s.id}: missing ref file {f.relative_to(p.dir)}")
        if s.chain_from and s.chain_from not in seen:
            errors.append(f"{s.id}: chain_from '{s.chain_from}' must be an earlier shot")
        if s.mode == "frames" and not (s.chain_from or s.refs):
            errors.append(f"{s.id}: frames mode needs chain_from or a ref image")
        seen.add(s.id)
    for c in p.characters:
        for r in c.refs:
            if not (p.dir / r).exists():
                errors.append(f"character {c.id}: missing ref file {r}")
    return errors
