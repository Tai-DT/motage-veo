"""Subtitle / overlay cards rendered as transparent PNGs (Pillow).

Homebrew ffmpeg ships without libass/drawtext, so text is rasterised here and
composited with ffmpeg's overlay filter. Supports furigana markup:
    会議[かいぎ]を始めます  -> かいぎ drawn small above 会議
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uff00-\uffef々]")
RUBY_TOKEN = re.compile(r"([\u3400-\u9fff々]+)\[([^\]]+)\]")
EMOJI = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]")

FONT_JA = os.environ.get("MOTAGE_FONT_JA", "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc")
FONT_LATIN = os.environ.get("MOTAGE_FONT_LATIN", "/System/Library/Fonts/Supplemental/Arial Bold.ttf")
FONT_FALLBACK = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"

WHITE = (255, 255, 255, 255)
BLACK = (0, 0, 0, 255)
YELLOW = (255, 214, 10, 255)


@dataclass
class Cue:
    start: float
    end: float
    text: str = ""
    kind: str = "caption"  # caption | word_card | title
    word: str | None = None
    reading: str | None = None
    meaning: str | None = None


def font_path(text: str) -> str:
    p = FONT_JA if CJK.search(text) else FONT_LATIN
    return p if Path(p).exists() else FONT_FALLBACK


def get_font(text: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_path(text), size)


def parse_ruby(text: str) -> list[tuple[str, str | None]]:
    runs: list[tuple[str, str | None]] = []
    pos = 0
    for m in RUBY_TOKEN.finditer(text):
        if m.start() > pos:
            runs.append((text[pos:m.start()], None))
        runs.append((m.group(1), m.group(2)))
        pos = m.end()
    if pos < len(text):
        runs.append((text[pos:], None))
    return runs


def _units(runs: list[tuple[str, str | None]]) -> list[tuple[str, str | None]]:
    """Break plain runs into wrap units (chars for CJK, words for Latin)."""
    out: list[tuple[str, str | None]] = []
    for base, ruby in runs:
        if ruby is not None:
            out.append((base, ruby))
        elif CJK.search(base):
            out += [(ch, None) for ch in base]
        else:
            out += [(w, None) for w in re.findall(r"\S+\s*|\s+", base)]
    return out


def wrap(text: str, font: ImageFont.FreeTypeFont, max_w: float) -> list[list[tuple[str, str | None]]]:
    lines: list[list[tuple[str, str | None]]] = [[]]
    width = 0.0
    for base, ruby in _units(parse_ruby(text)):
        w = font.getlength(base)
        if lines[-1] and width + w > max_w:
            lines.append([])
            width = 0.0
            base = base.lstrip() if ruby is None else base
            w = font.getlength(base)
        lines[-1].append((base, ruby))
        width += w
    return [ln for ln in lines if ln]


def _draw_line(draw, runs, cx, y, size, fill=WHITE, stroke=True) -> None:
    text = "".join(b for b, _ in runs).rstrip()
    f = get_font(text, size)
    rsize = max(12, int(size * 0.45))
    total = sum(f.getlength(b) for b, _ in runs)
    x = cx - total / 2
    sw = max(2, int(size * 0.09)) if stroke else 0
    for base, ruby in runs:
        bw = f.getlength(base)
        draw.text((x, y), base, font=f, fill=fill, stroke_width=sw, stroke_fill=BLACK)
        if ruby:
            rf = get_font(ruby, rsize)
            rw = rf.getlength(ruby)
            draw.text((x + bw / 2 - rw / 2, y - rsize * 1.1), ruby, font=rf, fill=fill,
                      stroke_width=max(1, sw // 2), stroke_fill=BLACK)
        x += bw


def _caption(img: Image.Image, cue: Cue, style: str) -> None:
    W, H = img.size
    d = ImageDraw.Draw(img)
    size = int(min(W, H) * (0.062 if style == "social" else 0.054))
    has_ruby = bool(RUBY_TOKEN.search(cue.text))
    line_h = size * (1.25 + (0.55 if has_ruby else 0))
    lines = wrap(cue.text, get_font(cue.text, size), W * 0.86)
    anchor = {True: 0.74, False: 0.82}[H > W] if W != H else 0.80
    y0 = H * anchor - (len(lines) - 1) * line_h / 2 - size / 2
    fill = YELLOW if style == "social" and not CJK.search(cue.text) else WHITE
    for i, ln in enumerate(lines):
        _draw_line(d, ln, W / 2, y0 + i * line_h, size, fill=fill)


def _word_card(img: Image.Image, cue: Cue) -> None:
    W, H = img.size
    d = ImageDraw.Draw(img)
    m = min(W, H)
    fw, fr, fm = int(m * 0.092), int(m * 0.038), int(m * 0.044)
    word = cue.word or ""
    reading = cue.reading if (cue.reading and cue.reading != word) else ""
    meaning = cue.meaning or ""
    card_w = W * 0.84
    if word:
        wf = get_font(word, fw)
        if wf.getlength(word) > card_w * 0.88:
            fw = max(24, int(fw * (card_w * 0.88) / wf.getlength(word)))
    m_lines = wrap(meaning, get_font(meaning, fm), card_w * 0.9) if meaning else []
    card_h = (fr * 1.35 if reading else 0) + fw * 1.18 + fm * 1.25 * max(1, len(m_lines)) + m * 0.042
    top = H * (0.03 if H > W else 0.05)
    d.rounded_rectangle([(W - card_w) / 2, top, (W + card_w) / 2, top + card_h],
                        radius=int(m * 0.032), fill=(10, 14, 30, 185))
    y = top + m * 0.02
    if reading:
        rf = get_font(reading, fr)
        d.text((W / 2 - rf.getlength(reading) / 2, y), reading, font=rf, fill=WHITE)
        y += fr * 1.35
    if word:
        wf = get_font(word, fw)
        d.text((W / 2 - wf.getlength(word) / 2, y), word, font=wf, fill=WHITE,
               stroke_width=int(fw * 0.03), stroke_fill=BLACK)
    y += fw * 1.18
    for ln in m_lines:
        _draw_line(d, ln, W / 2, y, fm, fill=YELLOW, stroke=False)
        y += fm * 1.25


def _title(img: Image.Image, cue: Cue) -> None:
    W, H = img.size
    d = ImageDraw.Draw(img)
    size = int(min(W, H) * 0.085)
    lines = wrap(cue.text, get_font(cue.text, size), W * 0.8)
    lh = size * 1.3
    box_h = lh * len(lines) + size * 0.8
    top = H * 0.5 - box_h / 2
    d.rounded_rectangle([W * 0.06, top, W * 0.94, top + box_h], radius=int(size * 0.4),
                        fill=(0, 0, 0, 150))
    for i, ln in enumerate(lines):
        _draw_line(d, ln, W / 2, top + size * 0.4 + i * lh, size)


def _badge(img: Image.Image, cue: Cue) -> None:
    W, H = img.size
    d = ImageDraw.Draw(img)
    size = int(min(W, H) * 0.048)
    lines = wrap(cue.text, get_font(cue.text, size), W * 0.78)
    if not lines:
        return
    f = get_font(cue.text, size)
    max_w = max(sum(f.getlength(b) for b, _ in ln) for ln in lines)
    lh = size * 1.25
    pad_x, pad_y = size * 0.7, size * 0.35
    box_w = min(W * 0.88, max_w + pad_x * 2)
    box_h = lh * len(lines) + pad_y * 2
    top = H * 0.08
    d.rounded_rectangle([(W - box_w) / 2, top, (W + box_w) / 2, top + box_h],
                        radius=int(size * 0.55), fill=(12, 16, 28, 175))
    for i, ln in enumerate(lines):
        _draw_line(d, ln, W / 2, top + pad_y + i * lh, size, fill=YELLOW, stroke=False)


def render_cue(cue: Cue, size: tuple[int, int], style: str, out: Path) -> Path:
    cue = Cue(**{**cue.__dict__, "text": EMOJI.sub("", cue.text).strip()})
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    if cue.kind == "word_card":
        _word_card(img, cue)
    elif cue.kind == "title":
        _title(img, cue)
    elif cue.kind == "badge":
        _badge(img, cue)
    else:
        _caption(img, cue, style)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def chunk(text: str, start: float, end: float, max_chars: int) -> list[Cue]:
    """Split a voiceover line into caption cues, time allocated by length."""
    cjk = bool(CJK.search(text))
    if cjk:
        parts = [p for p in re.split(r"(?<=[。！？、])", text) if p.strip()]
    else:
        words, parts, cur = text.split(), [], ""
        for w in words:
            if cur and len(cur) + 1 + len(w) > max_chars:
                parts.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        if cur:
            parts.append(cur)
    merged: list[str] = []
    for p in parts:  # merge tiny CJK fragments
        visible = len(RUBY_TOKEN.sub(r"\1", p))
        if merged and cjk and len(RUBY_TOKEN.sub(r"\1", merged[-1])) + visible <= max_chars:
            merged[-1] += p
        else:
            merged.append(p)
    total = sum(len(p) for p in merged) or 1
    cues, t = [], start
    for p in merged:
        dt = (end - start) * len(p) / total
        cues.append(Cue(start=t, end=t + dt, text=p.strip()))
        t += dt
    return cues
