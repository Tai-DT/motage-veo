"""Free TTS via edge-tts, with an on-disk cache."""
from __future__ import annotations

import asyncio
import hashlib
import os
import re
from pathlib import Path

from ..ffutil import duration

VOICES = {
    "vi": os.environ.get("MOTAGE_VOICE_VI", "vi-VN-HoaiMyNeural"),
    "ja": os.environ.get("MOTAGE_VOICE_JA", "ja-JP-NanamiNeural"),
    "en": os.environ.get("MOTAGE_VOICE_EN", "en-US-AriaNeural"),
}

RUBY = re.compile(r"\[[^\]]*\]")


def speakable(text: str) -> str:
    """Strip furigana markup: 会議[かいぎ] -> 会議."""
    return RUBY.sub("", text).strip()


def synth(text: str, lang: str, out_dir: Path, rate: str = "+0%") -> tuple[Path, float]:
    import edge_tts

    voice = VOICES.get(lang)
    if not voice:
        raise ValueError(f"no TTS voice configured for language {lang!r}")
    clean = speakable(text)
    key = hashlib.sha1(f"{voice}|{rate}|{clean}".encode()).hexdigest()[:16]
    out = out_dir / f"tts_{lang}_{key}.mp3"
    if not out.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".part.mp3")
        asyncio.run(edge_tts.Communicate(clean, voice, rate=rate).save(str(tmp)))
        tmp.replace(out)
    return out, duration(out)
