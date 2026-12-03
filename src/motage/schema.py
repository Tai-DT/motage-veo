"""Pydantic models for projects/<id>/project.yaml (spec §4)."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, PrivateAttr

ShotState = Literal["planned", "submitted", "generated", "selected", "rendered", "needs_human"]
Mode = Literal["text", "frames", "ingredients"]


class Take(BaseModel):
    file: str | None = None  # relative to project dir
    flow_clip_id: str | None = None
    score: float | None = None
    notes: str = ""


class Character(BaseModel):
    id: str
    description: str
    refs: list[str] = Field(default_factory=list)  # relative image paths


class Overlay(BaseModel):
    kind: Literal["word_card", "caption", "cta"] = "caption"
    text: str | None = None
    word: str | None = None
    reading: str | None = None
    meaning: str | None = None


class Shot(BaseModel):
    id: str
    prompt: str
    mode: Mode = "text"
    refs: list[str] = Field(default_factory=list)  # character ids or file paths
    duration: float = 8.0
    voiceover: dict[str, str] = Field(default_factory=dict)  # lang -> text
    subtitle: dict[str, str] = Field(default_factory=dict)  # lang -> text (defaults to voiceover)
    overlay: Overlay | None = None
    chain_from: str | None = None
    state: ShotState = "planned"
    takes: list[Take] = Field(default_factory=list)
    selected: int | None = None  # index into takes
    attempts: int = 0
    pending_clip_ids: list[str] = Field(default_factory=list)  # submitted, not yet downloaded


class Language(BaseModel):
    voice: list[str] = Field(default_factory=lambda: ["vi"])
    subtitles: list[str] = Field(default_factory=lambda: ["vi"])
    furigana: bool = False


class Models(BaseModel):
    draft: str = "veo-3.1-fast"
    final: str = "veo-3.1-quality"


class Project(BaseModel):
    id: str
    template: str
    title: str
    aspect: str = "9:16"
    export_ratios: list[str] = Field(default_factory=list)
    language: Language = Field(default_factory=Language)
    credit_budget: int = 200
    credits_used: int = 0
    models: Models = Field(default_factory=Models)
    takes_per_shot: int = 2
    music: str | None = None  # tag = subfolder of assets/music
    brand: bool = True
    caption_style: Literal["social", "vocab", "story", "ad"] = "social"
    flow_project_url: str | None = None
    characters: list[Character] = Field(default_factory=list)
    shots: list[Shot] = Field(default_factory=list)

    _dir: Path | None = PrivateAttr(default=None)

    @property
    def dir(self) -> Path:
        if self._dir is None:
            raise RuntimeError("project directory not bound; use project.load()")
        return self._dir

    def shot(self, shot_id: str) -> Shot:
        for s in self.shots:
            if s.id == shot_id:
                return s
        raise KeyError(f"unknown shot: {shot_id}")

    def character(self, cid: str) -> Character | None:
        return next((c for c in self.characters if c.id == cid), None)

    def ratios(self) -> list[str]:
        out = [self.aspect]
        out += [r for r in self.export_ratios if r != self.aspect]
        return out
