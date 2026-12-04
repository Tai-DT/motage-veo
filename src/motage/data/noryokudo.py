"""Read-only loader for Noryokudo JLPT vocabulary lessons."""
from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ROOT = Path(os.environ.get("NORYOKUDO_HOME", "/Volumes/SecondaryDisk/Kai-dev/noryokudo"))


@dataclass
class VocabItem:
    id: int
    word: str
    reading: str
    meanings: list[str]
    furigana_ruby: str
    example_ja: str | None = None
    example_vi: str | None = None

    @property
    def meaning(self) -> str:
        return ", ".join(self.meanings[:2])


def _furigana_markup(expr: str, raw_furi: str) -> str:
    try:
        tokens = json.loads(raw_furi or "[]")
    except Exception:
        return expr
    if not isinstance(tokens, list) or not tokens:
        return expr
    out = []
    for tok in tokens:
        base = tok.get("ruby", "")
        rt = tok.get("rt")
        out.append(f"{base}[{rt}]" if rt and rt != base else base)
    return "".join(out) or expr


def load_lesson(level: str, lesson_no: int, limit: int | None = None, offset: int = 0,
                root: Path = DEFAULT_ROOT) -> tuple[str, list[VocabItem]]:
    ledger = root / "data" / "interim" / "curriculum_ledger.json"
    db = root / "data" / "jlpt.sqlite"
    if not ledger.exists() or not db.exists():
        raise FileNotFoundError(f"Noryokudo data not found under {root}")
    data = json.loads(ledger.read_text(encoding="utf-8"))
    if data.get("level", "").upper() != level.upper():
        raise ValueError(f"curriculum_ledger level is {data.get('level')}, expected {level}")
    lesson = next((ls for ls in data.get("lessons", []) if ls.get("lesson_no") == lesson_no), None)
    if lesson is None:
        raise ValueError(f"lesson {lesson_no} not found for {level}")

    vocabs = [it for it in lesson.get("items", []) if it.get("item_type") == "vocab"]
    vocabs = vocabs[offset: offset + limit if limit else None]

    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    items: list[VocabItem] = []
    try:
        for it in vocabs:
            cid = int(it["corpus_id"])
            row = con.execute(
                "SELECT id, expression, reading, furigana, gloss_vi FROM vocab WHERE id=?", (cid,)
            ).fetchone()
            if not row:
                q = con.execute("SELECT merged_into FROM vocab_quarantine WHERE orig_id=?", (cid,)).fetchone()
                if q and q[0]:
                    row = con.execute(
                        "SELECT id, expression, reading, furigana, gloss_vi FROM vocab WHERE id=?", (int(q[0]),)
                    ).fetchone()
            if row:
                vid, expr, rd, furi, gloss_raw = row
                try:
                    meanings = [str(x) for x in json.loads(gloss_raw or "[]")]
                except Exception:
                    meanings = [str(gloss_raw or "")]
                ruby = _furigana_markup(expr, furi)
            else:
                vid, expr, rd, meanings, ruby = cid, it["item_key"], it.get("disambiguator", ""), [], it["item_key"]
            ex = con.execute(
                "SELECT ja, vi FROM sentences WHERE ja LIKE ? AND level_est IN ('N5','N4') "
                "ORDER BY length(ja) LIMIT 1",
                (f"%{expr}%",),
            ).fetchone()
            items.append(VocabItem(
                id=vid, word=expr, reading=rd, meanings=meanings, furigana_ruby=ruby,
                example_ja=ex[0] if ex else None, example_vi=ex[1] if ex else None,
            ))
    finally:
        con.close()
    return lesson.get("title_vi", f"{level} Bài {lesson_no}"), items
