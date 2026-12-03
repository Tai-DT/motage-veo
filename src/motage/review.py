"""Auto-review support: frames for scoring, select / retry decisions (spec §5.5)."""
from __future__ import annotations

from pathlib import Path

from . import ffutil
from . import project as proj
from .queue import MAX_RETRIES
from .schema import Project

THRESHOLD = 7.0


def extract_frames(p: Project, only: list[str] | None = None, n: int = 4) -> dict[str, dict[int, list[str]]]:
    out: dict[str, dict[int, list[str]]] = {}
    for s in p.shots:
        if s.state != "generated" or (only and s.id not in only):
            continue
        out[s.id] = {}
        for i, t in enumerate(s.takes, start=1):
            if not t.file:
                continue
            clip = p.dir / t.file
            d = ffutil.duration(clip)
            frames: list[str] = []
            for k in range(n):
                dest = p.dir / "shots" / s.id / "frames" / f"take_{i}_{k}.jpg"
                ffutil.extract_frame(clip, d * (k + 0.5) / n, dest)
                frames.append(str(dest))
            out[s.id][i] = frames
    return out


def select(p: Project, shot_id: str, take_no: int, score: float | None = None, notes: str = "") -> None:
    s = p.shot(shot_id)
    if not 1 <= take_no <= len(s.takes):
        raise ValueError(f"{shot_id}: take {take_no} does not exist ({len(s.takes)} takes)")
    s.selected = take_no - 1
    if score is not None:
        s.takes[take_no - 1].score = score
    if notes:
        s.takes[take_no - 1].notes = notes
    proj.transition(p, shot_id, "selected", f"take {take_no} score={score}")


def retry(p: Project, shot_id: str, prompt: str | None = None, notes: str = "") -> str:
    s = p.shot(shot_id)
    s.attempts += 1
    if prompt:
        s.prompt = prompt
    s.selected = None
    to = "needs_human" if s.attempts > MAX_RETRIES else "planned"
    proj.transition(p, shot_id, to, notes or "retry")
    return to


def apply_scores(p: Project, shot_id: str, scores: list[float], new_prompt: str | None = None,
                 notes: str = "") -> str:
    """Record scores for the shot's most recent takes (in order) and select or retry."""
    s = p.shot(shot_id)
    if not 1 <= len(scores) <= len(s.takes):
        raise ValueError(f"{shot_id}: got {len(scores)} scores for {len(s.takes)} takes")
    base = len(s.takes) - len(scores)
    for t, sc in zip(s.takes[base:], scores):
        t.score = sc
    best = max(range(len(scores)), key=lambda i: scores[i])
    if scores[best] >= THRESHOLD:
        select(p, shot_id, base + best + 1, scores[best], notes)
        return "selected"
    return retry(p, shot_id, new_prompt, notes or f"best score {scores[best]} < {THRESHOLD}")
