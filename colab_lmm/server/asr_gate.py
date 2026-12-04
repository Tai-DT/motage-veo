"""ASR pronunciation self-check gate with bounded kana/rate retry loop."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Callable

from motage.render.spoken import SpokenSegment
from .guard_ja import MorphAnalyzer, extract_ruby_readings, katakana_to_hiragana, strip_ruby_tags
from .stitcher import _ffprobe_duration

_STRIP_PUNCT_RE = re.compile(r"[\s.,!?;:\"'`()（）\[\]「」『』・、。！？〜ー\-]+")

_JA_DAYS_1_TO_10 = {
    "1": "ついたち",
    "2": "ふつか",
    "3": "みっか",
    "4": "よっか",
    "5": "いつか",
    "6": "むいか",
    "7": "なのか",
    "8": "ようか",
    "9": "ここのか",
    "10": "とおか",
}
_JA_DIGIT_READINGS = {
    "0": "ぜろ",
    "1": "いち",
    "2": "に",
    "3": "さん",
    "4": "よん",
    "5": "ご",
    "6": "ろく",
    "7": "なな",
    "8": "はち",
    "9": "きゅう",
}


def _normalize_ja_numerals(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text)
    norm = re.sub(r"(?<!\d)(10|[1-9])日", lambda m: _JA_DAYS_1_TO_10[m.group(1)], norm)
    return re.sub(r"(?<!\d)([0-9])(?!\d)", lambda m: _JA_DIGIT_READINGS[m.group(1)], norm)

SynthOnceFn = Callable[[str, str, float], Path]
TranscribeFn = Callable[[Path, str], str]


def _normalize_text(text: str, lang: str, keep_vi_tones: bool = True) -> str:
    norm = unicodedata.normalize("NFC", text).lower().strip()
    if lang == "ja":
        norm = katakana_to_hiragana(strip_ruby_tags(norm))
    elif not keep_vi_tones:
        nfd = unicodedata.normalize("NFD", norm)
        norm = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return _STRIP_PUNCT_RE.sub("", norm)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def cer(hyp: str, ref: str, *, lang: str = "vi", keep_vi_tones: bool = True) -> float:
    """Normalized Character / Kana Error Rate between ASR hypothesis and reference."""
    h = _normalize_text(hyp, lang=lang, keep_vi_tones=keep_vi_tones)
    r = _normalize_text(ref, lang=lang, keep_vi_tones=keep_vi_tones)
    if not r:
        return 0.0 if not h else 1.0
    return _levenshtein(h, r) / max(1, len(r))


def _to_kana_for_compare(
    text: str,
    analyzer: MorphAnalyzer | None,
    overrides: dict[str, str] | None = None,
) -> str:
    clean = _normalize_ja_numerals(strip_ruby_tags(text))
    if analyzer is None:
        return katakana_to_hiragana(clean)
    ov = overrides or {}
    if clean in ov:
        return katakana_to_hiragana(ov[clean])
    tokens = analyzer.tokenize(clean)
    return "".join(katakana_to_hiragana(ov.get(t.surface) or t.reading_kana or t.surface) for t in tokens)


def synthesize_with_asr_gate(
    synth_once: SynthOnceFn,
    transcribe: TranscribeFn,
    seg: SpokenSegment,
    *,
    analyzer: MorphAnalyzer | None = None,
    kanji_overrides: dict[str, str] | None = None,
    max_retries: int = 2,
    max_ker_ja: float = 0.05,
    max_cer_vi: float = 0.08,
) -> tuple[Path, dict]:
    """Synthesize a segment and verify via ASR, retrying up to max_retries with kana/rate fallback."""
    cur_text = seg.effective_text
    cur_rate = seg.rate
    ref_target = (
        (seg.reading_kana or cur_text) if seg.lang == "ja" else cur_text
    )
    threshold = max_ker_ja if seg.lang == "ja" else max_cer_vi
    overrides: dict[str, str] = {}
    if seg.lang == "ja":
        for surf, rk in extract_ruby_readings(seg.text):
            if rk:
                overrides[surf] = rk
        if kanji_overrides:
            overrides.update(kanji_overrides)

    best_path: Path | None = None
    best_err = float("inf")
    best_hyp = ""
    attempts_log: list[dict] = []

    for attempt in range(max_retries + 1):
        wav = synth_once(cur_text, seg.lang, cur_rate)
        dur = _ffprobe_duration(wav)
        if dur < 0.08:
            err = 1.0
            hyp = ""
        else:
            hyp = transcribe(wav, seg.lang)
            hyp_cmp = _to_kana_for_compare(hyp, analyzer, overrides=overrides) if seg.lang == "ja" else hyp
            err = cer(hyp_cmp, ref_target, lang=seg.lang, keep_vi_tones=True)

        attempts_log.append(
            {"attempt": attempt + 1, "text": cur_text, "rate": cur_rate, "hyp": hyp, "err": round(err, 4)}
        )
        if err < best_err:
            best_err = err
            best_path = wav
            best_hyp = hyp
        if err <= threshold:
            return wav, {
                "passed": True,
                "attempts": attempt + 1,
                "error_rate": round(err, 4),
                "hypothesis": hyp,
                "reference": ref_target,
                "history": attempts_log,
            }

        # Fallback strategy for next retry
        if seg.lang == "ja" and seg.reading_kana:
            cur_text = seg.reading_kana
            cur_rate = round(max(0.84, cur_rate * 0.94), 2)
        else:
            cur_rate = round(max(0.88, cur_rate * 0.95), 2)

    assert best_path is not None
    return best_path, {
        "passed": False,
        "attempts": max_retries + 1,
        "error_rate": round(best_err, 4),
        "hypothesis": best_hyp,
        "reference": ref_target,
        "history": attempts_log,
    }
