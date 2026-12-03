"""Resumable generation queue: submit -> wait -> download (spec §5.2, §6)."""
from __future__ import annotations

from collections import deque
from pathlib import Path

from . import credits, ffutil
from . import project as proj
from .flow.driver import FlowDriver
from .flow.errors import FlowTimeout
from .schema import Project, Shot, Take

MAX_RETRIES = 2


def last_frame(clip: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffutil.run(["ffmpeg", "-y", "-v", "error", "-sseof", "-0.2", "-i", str(clip),
                "-frames:v", "1", "-q:v", "2", str(dest)])
    return dest


def _fail(p: Project, s: Shot, why: str) -> None:
    s.attempts += 1
    s.pending_clip_ids = []
    proj.transition(p, s.id, "needs_human" if s.attempts > MAX_RETRIES else "planned", why)


def harvest(p: Project, drv: FlowDriver, s: Shot, timeout_s: float) -> None:
    try:
        states = drv.wait_done(s.pending_clip_ids, timeout_s)
    except FlowTimeout as e:
        _fail(p, s, str(e))
        return
    got = 0
    for cid, st in states.items():
        if st != "ready":
            continue
        if any(t.flow_clip_id == cid for t in s.takes):
            continue
        n = len(s.takes) + 1
        dest = p.dir / "shots" / s.id / f"take_{n}.mp4"
        drv.download(cid, dest)
        s.takes.append(Take(file=str(dest.relative_to(p.dir)), flow_clip_id=cid))
        got += 1
        proj.save(p)
    if got == 0 and not any(t.flow_clip_id in states for t in s.takes):
        _fail(p, s, f"all takes failed: {states}")
        return
    s.pending_clip_ids = []
    proj.transition(p, s.id, "generated", f"{got} take(s) downloaded")


def _inputs(p: Project, s: Shot) -> tuple[list[Path], Path | None] | None:
    """Ref images and first frame for a shot; None if a chained shot isn't ready."""
    first = None
    if s.chain_from:
        src = p.shot(s.chain_from)
        if src.selected is None:
            return None
        first = last_frame(p.dir / src.takes[src.selected].file, p.dir / "shots" / s.id / "first_frame.jpg")
    refs = proj.ref_paths(p, s.refs) if s.mode == "ingredients" else []
    if s.mode == "frames" and not first:
        refs, first = [], (proj.ref_paths(p, s.refs) or [None])[0]
    return refs, first


def run(p: Project, drv: FlowDriver, only: list[str] | None = None, final: bool = False,
        max_inflight: int = 2, timeout_s: float = 420) -> dict:
    model = p.models.final if final else p.models.draft
    summary: dict = {"submitted": [], "generated": [], "waiting_chain": [], "skipped": []}
    p.flow_project_url = drv.open_project(p.flow_project_url, p.title)
    proj.save(p)

    targets = [s for s in p.shots if not only or s.id in only]
    inflight: deque[Shot] = deque()
    for s in targets:  # resume: already submitted, not downloaded
        if s.state == "submitted":
            if s.pending_clip_ids:
                inflight.append(s)
            else:
                proj.transition(p, s.id, "planned", "resume: no clip ids recorded")

    def drain(limit: int) -> None:
        while len(inflight) > limit:
            s = inflight.popleft()
            harvest(p, drv, s, timeout_s)
            if s.state == "generated":
                summary["generated"].append(s.id)

    for s in targets:
        if s.state != "planned":
            if s.state != "submitted":
                summary["skipped"].append(s.id)
            continue
        drain(max_inflight - 1)
        inputs = _inputs(p, s)
        if inputs is None:
            summary["waiting_chain"].append(s.id)
            continue
        refs, first = inputs
        cost = credits.cost_of(model, s.mode, p.takes_per_shot)
        credits.check(p, cost)
        ids = drv.submit(s.prompt, s.mode, model, p.aspect, p.takes_per_shot, refs, first)
        s.pending_clip_ids = ids
        p.credits_used += cost
        proj.transition(p, s.id, "submitted", f"model={model} clips={ids}")
        summary["submitted"].append(s.id)
        inflight.append(s)
    drain(0)
    summary["credits_used"] = p.credits_used
    return summary


def make_refs(p: Project, drv: FlowDriver, model: str = "image") -> list[str]:
    """Generate a character/product sheet in Flow for every character without refs."""
    made = []
    p.flow_project_url = drv.open_project(p.flow_project_url, p.title)
    proj.save(p)
    for c in p.characters:
        if c.refs:
            continue
        prompt = (f"Character reference sheet, full body front view and close-up face, plain light grey "
                  f"background, consistent design, photorealistic: {c.description}")
        ids = drv.submit(prompt, "image", model, "16:9", 1)
        states = drv.wait_done(ids, 180)
        cid = next((i for i, st in states.items() if st == "ready"), None)
        if not cid:
            continue
        dest = p.dir / "refs" / f"{c.id}_sheet.png"
        drv.download(cid, dest)
        c.refs = [str(dest.relative_to(p.dir))]
        made.append(c.id)
        proj.save(p)
    return made
