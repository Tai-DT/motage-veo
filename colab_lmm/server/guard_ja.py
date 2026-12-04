"""Deterministic Japanese Kanji reading guard modeled on Noryokudo's UniDic verifier."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol


_RUBY_PAIR_RE = re.compile(r"([\u4e00-\u9fff々ヶ〆〇A-Za-z0-9]+)\[([^\]]+)\]")
_ANY_RUBY_RE = re.compile(r"\[[^\]]*\]")


@dataclass(frozen=True)
class MorphToken:
    surface: str
    reading_kana: str


class MorphAnalyzer(Protocol):
    def tokenize(self, text: str) -> list[MorphToken]: ...


class FugashiAnalyzer:
    """Lazy wrapper around fugashi.Tagger (UniDic/UniDic-lite)."""

    def __init__(self) -> None:
        from fugashi import Tagger  # type: ignore[import-not-found]

        self._tagger = Tagger()

    def tokenize(self, text: str) -> list[MorphToken]:
        tokens: list[MorphToken] = []
        for word in self._tagger(text):
            feat = getattr(word, "feature", None)
            kana = ""
            if feat is not None:
                kana = getattr(feat, "pron", None) or getattr(feat, "kana", None) or ""
                if (not kana or kana == "*") and isinstance(feat, (tuple, list)) and len(feat) > 7:
                    kana = feat[7]
            if not kana or kana == "*":
                kana = word.surface
            tokens.append(MorphToken(surface=word.surface, reading_kana=str(kana)))
        return tokens


def katakana_to_hiragana(text: str) -> str:
    """Normalize fullwidth Katakana characters to Hiragana while preserving 'ー' and symbols."""
    chars: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            chars.append(chr(code - 0x60))
        else:
            chars.append(ch)
    return "".join(chars)


def strip_ruby_tags(text: str) -> str:
    """Strip bracket furigana tags from Japanese text."""
    return _ANY_RUBY_RE.sub("", text).strip()


def extract_ruby_readings(ruby_text: str) -> list[tuple[str, str | None]]:
    """Split '私[わたし]は学生[がくせい]です。' into [('私','わたし'), ('は',None), ...]."""
    out: list[tuple[str, str | None]] = []
    pos = 0
    for match in _RUBY_PAIR_RE.finditer(ruby_text):
        if match.start() > pos:
            plain = strip_ruby_tags(ruby_text[pos:match.start()])
            if plain:
                out.append((plain, None))
        out.append((match.group(1), match.group(2)))
        pos = match.end()
    if pos < len(ruby_text):
        tail = strip_ruby_tags(ruby_text[pos:])
        if tail:
            out.append((tail, None))
    return out


_KANJI_RE = re.compile(r"[\u4e00-\u9fff々ヶ〆〇]")


def _tokens_kana_for_span(
    plain: str,
    tokens: list[MorphToken],
    span_start: int,
    span_end: int,
) -> str:
    """Collect normalized hiragana produced by tokens overlapping [span_start, span_end)."""
    cursor = 0
    pieces: list[str] = []
    for tok in tokens:
        idx = plain.find(tok.surface, cursor)
        tok_start = idx if idx >= 0 else cursor
        tok_end = tok_start + len(tok.surface)
        cursor = tok_end
        if tok_end <= span_start or tok_start >= span_end:
            continue
        overlap_start = max(tok_start, span_start)
        overlap_end = min(tok_end, span_end)
        overlap_text = plain[overlap_start:overlap_end]
        if (tok_start < span_start or tok_end > span_end) and not _KANJI_RE.search(overlap_text):
            pieces.append(katakana_to_hiragana(overlap_text))
            continue
        reading = katakana_to_hiragana(tok.reading_kana or tok.surface)
        # Handle okurigana inside a single UniDic token (e.g. token '行く' vs ruby span '行')
        if tok_end > span_end:
            suffix_hira = katakana_to_hiragana(plain[span_end:tok_end])
            if reading.endswith(suffix_hira) and len(reading) > len(suffix_hira):
                reading = reading[: -len(suffix_hira)]
        if tok_start < span_start:
            prefix = katakana_to_hiragana(plain[tok_start:span_start])
            if reading.startswith(prefix) and len(reading) > len(prefix):
                reading = reading[len(prefix) :]
        pieces.append(reading)
    return "".join(pieces)


def guard_ja_segment(
    text: str,
    analyzer: MorphAnalyzer,
    expected_word: str | None = None,
    expected_reading: str | None = None,
) -> tuple[str, str, bool]:
    """Verify Japanese Kanji readings with morphological analysis; force kana on mismatches.

    Returns (synth_text, reading_kana, replaced).
    """
    plain = strip_ruby_tags(text)
    if not plain:
        return "", "", False

    tokens = analyzer.tokenize(plain)
    analyzer_full_kana = "".join(katakana_to_hiragana(t.reading_kana or t.surface) for t in tokens)

    # Keyword-level exact check against DB reading
    if expected_word and expected_reading and plain.rstrip("。") == expected_word:
        exp_hira = katakana_to_hiragana(expected_reading)
        got_hira = analyzer_full_kana.rstrip("。")
        if got_hira != exp_hira:
            punct = "。" if plain.endswith("。") else ""
            return f"{expected_reading}{punct}", f"{exp_hira}{punct}", True
        return plain, f"{exp_hira}{'。' if plain.endswith('。') else ''}", False

    parts = extract_ruby_readings(text)
    has_ruby = any(rt is not None for _, rt in parts)
    if not has_ruby:
        return plain, analyzer_full_kana, False

    synth_pieces: list[str] = []
    kana_pieces: list[str] = []
    replaced = False
    cursor = 0

    for surface, rt in parts:
        start = cursor
        end = start + len(surface)
        cursor = end
        if rt is None:
            synth_pieces.append(surface)
            span_kana = _tokens_kana_for_span(plain, tokens, start, end)
            kana_pieces.append(span_kana or katakana_to_hiragana(surface))
            continue

        rt_hira = katakana_to_hiragana(rt)
        got_hira = _tokens_kana_for_span(plain, tokens, start, end)
        kana_pieces.append(rt_hira)
        if got_hira != rt_hira:
            synth_pieces.append(rt)
            replaced = True
        else:
            synth_pieces.append(surface)

    return "".join(synth_pieces), "".join(kana_pieces), replaced
