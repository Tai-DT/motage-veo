"""Pedagogical SpokenScript models, Vietnamese text normalization, and duration budgeting."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

LEAD_SEC = 0.4
GAP_SEC = 0.35
TAIL_SEC = 0.5

JA_MORAS_PER_SEC = 5.4
VI_SYLLABLES_PER_SEC = 4.2

_RUBY_TAG_RE = re.compile(r"\[[^\]]*\]")
_PAREN_RE = re.compile(r"\(([^)]*)\)|（([^）]*)）")
_WHITESPACE_RE = re.compile(r"\s+")
_JLPT_RE = re.compile(r"\bN([1-5])\b", re.IGNORECASE)

_DIGIT_WORDS_VI = {
    "0": "không",
    "1": "một",
    "2": "hai",
    "3": "ba",
    "4": "bốn",
    "5": "năm",
    "6": "sáu",
    "7": "bảy",
    "8": "tám",
    "9": "chín",
}

_SMALL_NUM_WORDS_VI = {
    "10": "mười",
    "11": "mười một",
    "12": "mười hai",
    "15": "mười lăm",
    "20": "hai mươi",
    "30": "ba mươi",
}


class ShotContext(BaseModel):
    """Input metadata sent to the Colab Layer-1 script LMM and TTS server."""

    shot_id: str = "shot"
    level: str = "N5"
    target_duration_sec: float = 8.0
    word: str | None = None
    reading: str | None = None
    meaning: str | None = None
    voiceover: dict[str, str] = Field(default_factory=dict)
    mode: Literal["per_lang_tracks", "interleaved"] = "per_lang_tracks"


class SpokenSegment(BaseModel):
    """Single synthesized speech segment bound to one language engine."""

    lang: Literal["ja", "vi"]
    text: str
    synth_text: str | None = None
    reading_kana: str | None = None
    rate: float = Field(default=0.95, ge=0.75, le=1.25)
    pause_after_ms: int = Field(default=200, ge=0, le=1500)

    @property
    def effective_text(self) -> str:
        return (self.synth_text if self.synth_text is not None else self.text).strip()


class SpokenScript(BaseModel):
    """Normalized bilingual teaching script produced by Layer 1."""

    shot_id: str = "shot"
    ja_segments: list[SpokenSegment] = Field(default_factory=list)
    vi_segments: list[SpokenSegment] = Field(default_factory=list)

    @property
    def all_segments(self) -> list[SpokenSegment]:
        return [*self.ja_segments, *self.vi_segments]

    @property
    def estimated_total_sec(self) -> float:
        total = 0.0
        for seg in self.all_segments:
            total += estimate_segment_sec(
                seg.reading_kana or seg.effective_text,
                seg.lang,
                seg.rate,
            )
            total += seg.pause_after_ms / 1000.0
        return round(total, 3)


def compute_vo_budget(duration_sec: float, num_tracks: int = 2) -> float:
    """Maximum total voiceover duration that avoids freezing the video tail in compose.py."""
    gaps = GAP_SEC * max(0, num_tracks - 1)
    return round(max(1.5, duration_sec - LEAD_SEC - TAIL_SEC - gaps), 3)


def strip_ruby_markup(text: str) -> str:
    """Convert '私[わたし]は学生[がくせい]です。' -> '私は学生です。'."""
    return _RUBY_TAG_RE.sub("", text).strip()


def ruby_to_kana_hint(text: str) -> str:
    """Convert '私[わたし]は学生[がくせい]です。' -> 'わたしはがくせいです。'."""
    return re.sub(r"([^\[\s、。！？]+)\[([^\]]+)\]", r"\2", text).strip()


def normalize_vi_for_speech(text: str) -> str:
    """Normalize Vietnamese text so TTS pronounces JLPT codes, numbers, and gloss punctuation smoothly."""
    out = text.strip()

    def _paren_sub(match: re.Match[str]) -> str:
        inner = (match.group(1) or match.group(2) or "").strip()
        if not inner:
            return ""
        # Decide before phonetic expansion so concise parentheticals like (N5) stay inline
        if len(inner.split()) <= 6:
            return f", {inner}"
        return ""

    out = _PAREN_RE.sub(_paren_sub, out)
    out = _JLPT_RE.sub(lambda m: f"Nờ {_DIGIT_WORDS_VI.get(m.group(1), m.group(1))}", out)
    out = re.sub(r"\bJLPT\b", "Giây eo pi ti", out)
    out = out.replace("・", " ").replace("／", ", ").replace("/", ", ").replace("~", " ").replace("～", " ")
    out = out.replace(";", ", ").replace("  ", " ")
    out = re.sub(r"\b(\d{1,2})\b", lambda m: _SMALL_NUM_WORDS_VI.get(
        m.group(1),
        _DIGIT_WORDS_VI.get(m.group(1), m.group(1)),
    ), out)
    out = re.sub(r"\s*,\s*,+", ", ", out)
    out = re.sub(r"\s+([,.!?])", r"\1", out)
    return _WHITESPACE_RE.sub(" ", out).strip()


def estimate_segment_sec(text: str, lang: str, rate: float = 1.0) -> float:
    """Estimate natural spoken duration conservatively from moras/syllables."""
    clean = strip_ruby_markup(text)
    if not clean:
        return 0.0
    if lang == "ja":
        moras = sum(1 for ch in clean if not ch.isspace() and ch not in "。、！？・「」")
        punct_pause = 0.18 * (clean.count("。") + clean.count("、"))
        base = max(0.35, moras / JA_MORAS_PER_SEC + punct_pause)
    else:
        words = [w for w in re.split(r"[\s,.!?:;]+", clean) if w]
        syllables = max(1, len(words))
        punct_pause = 0.16 * (clean.count(".") + clean.count(","))
        base = max(0.35, syllables / VI_SYLLABLES_PER_SEC + punct_pause)
    return base / max(0.7, rate)


def _trim_last_vi_clause(text: str) -> str:
    """Shorten Vietnamese explanation cleanly at sentence or comma boundaries (never mid-phrase)."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    if len(parts) > 1:
        longest_idx = max(range(len(parts)), key=lambda i: len(parts[i]))
        clauses = [c.strip() for c in parts[longest_idx].split(",") if c.strip()]
        if len(clauses) > 1:
            candidate = ", ".join(clauses[:-1]).rstrip(",:") + "."
            if "(" not in candidate or candidate.count("(") == candidate.count(")"):
                parts[longest_idx] = candidate
                return " ".join(parts)
        return " ".join(parts[:-1])
    clauses = [c.strip() for c in text.split(",") if c.strip()]
    if len(clauses) > 1:
        candidate = ", ".join(clauses[:-1]).rstrip(",:") + "."
        if "(" not in candidate or candidate.count("(") == candidate.count(")"):
            return candidate
    if len(parts) == 1 and ":" in text:
        head = text.split(":", 1)[0].strip().rstrip(",:")
        if head and not head.lower().endswith(("ví dụ", "chẳng hạn", "trong câu")):
            return f"{head}."
    words = text.split()
    if len(words) > 10:
        return " ".join(words[: max(6, int(len(words) * 0.72))]).rstrip(",:") + "."
    return text


def compact_script_to_budget(script: SpokenScript, budget_sec: float) -> SpokenScript:
    """Trim optional VI phrasing/pauses and nudge rate within safe bounds so audio never freezes video tail."""
    work = script.model_copy(deep=True)
    for _ in range(16):
        if work.estimated_total_sec <= budget_sec:
            return work
        # 1. Trim verbose Vietnamese gloss clauses first (never alter Japanese target sentence)
        if work.vi_segments:
            longest_vi = max(work.vi_segments, key=lambda s: len(s.text))
            trimmed = _trim_last_vi_clause(longest_vi.text)
            if trimmed != longest_vi.text:
                longest_vi.text = trimmed
                if longest_vi.synth_text is not None:
                    longest_vi.synth_text = trimmed
                continue
        # 2. Reduce excessive inter-segment pauses down to 120ms floor
        shrunk_pause = False
        for seg in reversed(work.all_segments):
            floor = 250 if seg.lang == "ja" else 120
            if seg.pause_after_ms > floor:
                seg.pause_after_ms = max(floor, seg.pause_after_ms - 80)
                shrunk_pause = True
                break
        if shrunk_pause:
            continue
        # 3. Gently raise VI rate up to 1.06, and JA rate up to 0.98 as a last resort
        bumped = False
        for seg in work.vi_segments:
            if seg.rate < 1.06:
                seg.rate = round(min(1.06, seg.rate + 0.04), 2)
                bumped = True
        if not bumped:
            for seg in work.ja_segments:
                if seg.rate < 0.98:
                    seg.rate = round(min(0.98, seg.rate + 0.03), 2)
                    bumped = True
        if not bumped:
            break
    return work


def _split_ja_sentences(raw_ja: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=。)\s*", raw_ja.strip()) if p.strip()]
    return parts or ([raw_ja.strip()] if raw_ja.strip() else [])


def _naturalize_vi_line(ctx: ShotContext, raw_vi: str) -> str:
    clean = normalize_vi_for_speech(raw_vi)
    if not clean:
        return ""
    if ctx.meaning:
        raw_parts = [p.strip() for p in re.split(r"(?<=[.!?])\s*", clean) if p.strip()]
        meaning_norm = normalize_vi_for_speech(ctx.meaning).rstrip(".")
        if len(raw_parts) >= 2:
            example = " ".join(raw_parts[1:])
            if not example.lower().startswith("ví dụ"):
                example = f"Ví dụ: {example[0].lower() + example[1:] if len(example) > 1 else example}"
            return f"Nghĩa là {meaning_norm}. {example}"
        return f"Nghĩa là {meaning_norm}."
    return clean


def fallback_rule_script(ctx: ShotContext) -> SpokenScript:
    """Deterministic pedagogical SpokenScript builder used both for bootstrapping data and rule fallback."""
    ja_raw = ctx.voiceover.get("ja", "").strip()
    vi_raw = ctx.voiceover.get("vi", "").strip()
    ja_segs: list[SpokenSegment] = []

    ja_parts = _split_ja_sentences(ja_raw)
    if ctx.word:
        if ja_parts and strip_ruby_markup(ja_parts[0]).rstrip("。") == ctx.word:
            ex_parts = ja_parts[1:]
        else:
            ex_parts = ja_parts
        ja_segs.append(
            SpokenSegment(
                lang="ja",
                text=ctx.word,
                synth_text=ctx.reading or ctx.word,
                reading_kana=ctx.reading or ctx.word,
                rate=0.88,
                pause_after_ms=360 if ex_parts else 220,
            )
        )
        for ex in ex_parts:
            ja_segs.append(
                SpokenSegment(
                    lang="ja",
                    text=ex,
                    synth_text=strip_ruby_markup(ex),
                    reading_kana=ruby_to_kana_hint(ex),
                    rate=0.94,
                    pause_after_ms=160,
                )
            )
    else:
        for ex in ja_parts:
            ja_segs.append(
                SpokenSegment(
                    lang="ja",
                    text=ex,
                    synth_text=strip_ruby_markup(ex),
                    reading_kana=ruby_to_kana_hint(ex),
                    rate=0.93,
                    pause_after_ms=160,
                )
            )

    vi_segs: list[SpokenSegment] = []
    vi_text = _naturalize_vi_line(ctx, vi_raw)
    if vi_text:
        vi_segs.append(
            SpokenSegment(
                lang="vi",
                text=vi_text,
                synth_text=vi_text,
                rate=0.96,
                pause_after_ms=150,
            )
        )

    num_tracks = int(bool(ja_segs)) + int(bool(vi_segs))
    budget = compute_vo_budget(ctx.target_duration_sec, max(1, num_tracks))
    return compact_script_to_budget(
        SpokenScript(shot_id=ctx.shot_id, ja_segments=ja_segs, vi_segments=vi_segs),
        budget_sec=budget,
    )
