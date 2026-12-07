"""Speech synthesis with Colab bilingual LMM+TTS server, disk cache, and edge-tts fallback."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import urllib.error
import urllib.request
import warnings
from pathlib import Path

from ..ffutil import RenderError, duration
from .spoken import ShotContext

VOICES = {
    "vi": os.environ.get("MOTAGE_VOICE_VI", "vi-VN-HoaiMyNeural"),
    "ja": os.environ.get("MOTAGE_VOICE_JA", "ja-JP-NanamiNeural"),
    "en": os.environ.get("MOTAGE_VOICE_EN", "en-US-AriaNeural"),
}

VI_VOICE_PROFILES = ("cute_female_2_blend", "warm_male_1_blend")
DEFAULT_VI_VOICE_PROFILE = "cute_female_2_blend"


def resolve_vi_voice_ref(profile: str | None = None) -> Path | None:
    """Return local WAV reference path for a curated Vietnamese voice profile if available."""
    name = (profile or os.environ.get("MOTAGE_VI_VOICE_PROFILE", DEFAULT_VI_VOICE_PROFILE)).strip()
    if not name:
        return None
    candidate = Path(__file__).resolve().parents[3] / "colab_lmm" / "voices" / f"{name}.wav"
    return candidate if candidate.exists() else None

RUBY = re.compile(r"\[[^\]]*\]")


class TTSError(RuntimeError):
    """Raised when strict TTS synthesis or Colab backend communication fails."""


def speakable(text: str) -> str:
    """Strip furigana markup: 会議[かいぎ] -> 会議."""
    return RUBY.sub("", text).strip()


def _active_backend() -> str:
    explicit = os.environ.get("MOTAGE_TTS_BACKEND", "").strip().lower()
    if explicit:
        return explicit
    if os.environ.get("MOTAGE_COLAB_TTS_URL", "").strip():
        return "colab"
    return "edge"


def _colab_cache_key(lang: str, rate: str, text: str, context: ShotContext | None) -> str:
    version = os.environ.get("MOTAGE_TTS_MODEL_VERSION", "bilingual-v1")
    payload = {
        "backend": "colab",
        "version": version,
        "lang": lang,
        "rate": rate,
        "text": text,
        "context": context.model_dump(mode="json") if context is not None else None,
    }
    voice_profile = os.environ.get("MOTAGE_VI_VOICE_PROFILE", "").strip()
    if voice_profile:
        payload["voice_profile"] = voice_profile
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def _synth_edge(text: str, lang: str, out_dir: Path, rate: str = "+0%") -> tuple[Path, float]:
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
        try:
            asyncio.run(edge_tts.Communicate(clean, voice, rate=rate).save(str(tmp)))
            tmp.replace(out)
        finally:
            if tmp.exists():
                tmp.unlink()
    return out, duration(out)


def _synth_colab(
    text: str,
    lang: str,
    out_dir: Path,
    rate: str = "+0%",
    context: ShotContext | None = None,
) -> tuple[Path, float]:
    key = _colab_cache_key(lang, rate, text, context)
    out = out_dir / f"colab_{lang}_{key}.wav"
    if out.exists():
        return out, duration(out)

    base_url = os.environ.get("MOTAGE_COLAB_TTS_URL", "").strip().rstrip("/")
    if not base_url:
        raise TTSError("MOTAGE_COLAB_TTS_URL is not configured for colab TTS backend")

    body_dict = {
        "text": text,
        "lang": lang,
        "rate": rate,
        "context": context.model_dump(mode="json") if context is not None else None,
    }
    voice_profile = os.environ.get("MOTAGE_VI_VOICE_PROFILE", "").strip()
    if voice_profile:
        body_dict["voice_profile"] = voice_profile
    body = json.dumps(body_dict, ensure_ascii=False).encode("utf-8")
    timeout = float(os.environ.get("MOTAGE_COLAB_TTS_TIMEOUT", "120"))
    req = urllib.request.Request(
        f"{base_url}/v1/synth_shot",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            audio_bytes = resp.read()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        raise TTSError(f"Colab TTS request failed ({base_url}): {exc}") from exc

    if status != 200 or len(audio_bytes) <= 44 or audio_bytes[:4] != b"RIFF":
        raise TTSError(f"Colab TTS returned invalid WAV response (status={status}, bytes={len(audio_bytes)})")

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.wav")
    try:
        tmp.write_bytes(audio_bytes)
        d = duration(tmp)
        if d <= 0.0:
            raise TTSError("Colab TTS returned zero-duration WAV")
        tmp.replace(out)
        return out, d
    except (RenderError, OSError) as exc:
        raise TTSError(f"Failed verifying Colab TTS audio: {exc}") from exc
    finally:
        if tmp.exists():
            tmp.unlink()


def synth(
    text: str,
    lang: str,
    out_dir: Path,
    rate: str = "+0%",
    context: ShotContext | None = None,
) -> tuple[Path, float]:
    """Synthesize spoken audio using configured backend (colab | edge) with disk caching."""
    backend = _active_backend()
    if backend == "colab":
        try:
            return _synth_colab(text, lang, out_dir, rate=rate, context=context)
        except TTSError as exc:
            if os.environ.get("MOTAGE_TTS_FALLBACK", "").strip().lower() == "edge":
                warnings.warn(f"Colab TTS failed ({exc}); falling back to edge-tts", stacklevel=2)
                return _synth_edge(text, lang, out_dir, rate=rate)
            raise
    if backend == "edge":
        return _synth_edge(text, lang, out_dir, rate=rate)
    raise ValueError(f"unsupported MOTAGE_TTS_BACKEND: {backend!r}")
