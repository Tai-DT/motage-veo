"""Tests for Colab TTS HTTP client, atomic caching, error handling, and compose integration."""
from __future__ import annotations

import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from motage.render import compose, tts
from motage.render.spoken import ShotContext
from motage.schema import Overlay, Shot, Take
from .conftest import make_clip


def _make_wav_bytes(tmp_path: Path, name: str = "sample.wav") -> bytes:
    p = tmp_path / name
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=520:duration=0.45:sample_rate=24000",
            str(p),
        ],
        check=True,
    )
    return p.read_bytes()


def test_colab_tts_client_caches_and_sends_shot_context(tmp_path: Path, monkeypatch):
    wav_bytes = _make_wav_bytes(tmp_path)
    received: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.end_headers()
            self.wfile.write(wav_bytes)

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("MOTAGE_TTS_BACKEND", "colab")
        monkeypatch.setenv("MOTAGE_COLAB_TTS_URL", f"http://127.0.0.1:{port}")
        monkeypatch.delenv("MOTAGE_TTS_FALLBACK", raising=False)

        ctx = ShotContext(
            shot_id="s01",
            target_duration_sec=8.0,
            word="学生",
            reading="がくせい",
            meaning="học sinh, sinh viên",
            voiceover={"ja": "学生。私は学生です。", "vi": "Học sinh. Tôi là sinh viên."},
        )
        out_dir = tmp_path / "cache"
        wav1, dur1 = tts.synth("学生。私は学生です。", "ja", out_dir, context=ctx)
        assert wav1.exists()
        assert dur1 > 0.3
        assert len(received) == 1
        assert received[0]["context"]["word"] == "学生"
        assert received[0]["lang"] == "ja"

        # Second call with identical inputs hits disk cache without HTTP request
        wav2, dur2 = tts.synth("学生。私は学生です。", "ja", out_dir, context=ctx)
        assert wav2 == wav1
        assert dur2 == dur1
        assert len(received) == 1

        # Offline cache hit also works without MOTAGE_COLAB_TTS_URL
        monkeypatch.delenv("MOTAGE_COLAB_TTS_URL")
        wav3, dur3 = tts.synth("学生。私は学生です。", "ja", out_dir, context=ctx)
        assert wav3 == wav1
        assert dur3 == dur1
    finally:
        server.shutdown()
        server.server_close()


def test_colab_tts_failure_strict_vs_fallback(tmp_path: Path, monkeypatch):
    class FailHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"gpu boom")

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), FailHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("MOTAGE_TTS_BACKEND", "colab")
        monkeypatch.setenv("MOTAGE_COLAB_TTS_URL", f"http://127.0.0.1:{port}")
        monkeypatch.delenv("MOTAGE_TTS_FALLBACK", raising=False)

        cache_dir = tmp_path / "strict_cache"
        with pytest.raises(tts.TTSError):
            tts.synth("xin chào", "vi", cache_dir)
        # Strict failure leaves no stale/empty file in cache
        assert not cache_dir.exists() or list(cache_dir.iterdir()) == []

        # Enable fallback explicitly
        wav_bytes = _make_wav_bytes(tmp_path, "edge.wav")

        def fake_edge(text: str, lang: str, out_dir: Path, rate: str = "+0%"):
            out_dir.mkdir(parents=True, exist_ok=True)
            p = out_dir / f"edge_{lang}.mp3"
            p.write_bytes(wav_bytes)
            return p, 0.45

        monkeypatch.setenv("MOTAGE_TTS_FALLBACK", "edge")
        monkeypatch.setattr(tts, "_synth_edge", fake_edge)
        fb_path, fb_dur = tts.synth("xin chào", "vi", cache_dir)
        assert fb_path.exists()
        assert fb_dur == 0.45
    finally:
        server.shutdown()
        server.server_close()


def test_compose_passes_shot_context_to_default_tts(tmp_project, tmp_path: Path, monkeypatch):
    wav_bytes = _make_wav_bytes(tmp_path)
    seen_contexts: list[ShotContext | None] = []

    def spy_synth(text: str, lang: str, out_dir: Path, rate: str = "+0%", context: ShotContext | None = None):
        seen_contexts.append(context)
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"{lang}.wav"
        p.write_bytes(wav_bytes)
        return p, 0.45

    monkeypatch.setattr(tts, "synth", spy_synth)
    p = tmp_project(aspect="9:16", brand=False, language={"voice": ["ja", "vi"], "subtitles": ["ja", "vi"], "furigana": True})
    clip = make_clip(p.dir / "shots/s01/take_1.mp4", seconds=2, audio=False)
    shot = Shot(
        id="s01",
        prompt="x",
        duration=8.0,
        voiceover={"ja": "学生。", "vi": "Học sinh."},
        overlay=Overlay(kind="word_card", word="学生", reading="がくせい", meaning="học sinh"),
        state="selected",
        selected=0,
        takes=[Take(file=str(clip.relative_to(p.dir)))],
    )
    seg = compose.shot_segment(p, shot, 0, (1080, 1920), synth=tts.synth)
    assert seg.path.exists()
    assert len(seen_contexts) == 2
    assert seen_contexts[0] is not None
    assert seen_contexts[0].word == "学生"
    assert seen_contexts[0].reading == "がくせい"
