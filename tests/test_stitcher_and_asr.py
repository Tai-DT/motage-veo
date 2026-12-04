"""Tests for -16 LUFS acoustic stitcher and ASR pronunciation self-check gate."""
import subprocess
from pathlib import Path

from colab_lmm.server.asr_gate import cer, synthesize_with_asr_gate
from colab_lmm.server.stitcher import measure_lufs, stitch_wavs
from motage.render.spoken import SpokenSegment


def _tone(path: Path, dur: float = 0.6) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={dur}:sample_rate=24000",
            str(path),
        ],
        check=True,
    )


def test_stitch_wavs_normalizes_around_minus16_lufs(tmp_path: Path):
    w1, w2 = tmp_path / "a.wav", tmp_path / "b.wav"
    _tone(w1, 0.5)
    _tone(w2, 0.5)
    out = stitch_wavs([(w1, 250), (w2, 120)], tmp_path / "out.wav")
    assert out.exists()
    lufs, tp = measure_lufs(out)
    assert -18.5 <= lufs <= -13.5
    assert tp <= -1.0


def test_asr_gate_switches_ja_to_kana_and_caps_retries(tmp_path: Path):
    calls: list[tuple[str, str, float]] = []

    def fake_synth(text: str, lang: str, rate: float) -> Path:
        p = tmp_path / f"try_{len(calls)}.wav"
        _tone(p, 0.45)
        calls.append((text, lang, rate))
        return p

    transcripts = iter(["おおや", "たいか"])
    seg = SpokenSegment(
        lang="ja",
        text="大家",
        synth_text="大家",
        reading_kana="たいか",
        rate=0.92,
        pause_after_ms=200,
    )
    out, report = synthesize_with_asr_gate(
        fake_synth,
        lambda _p, _lang: next(transcripts),
        seg,
        max_retries=2,
    )
    assert out.exists()
    assert len(calls) == 2
    assert calls[1][0] == "たいか"
    assert calls[1][2] < 0.92
    assert report["passed"] is True
    assert report["attempts"] == 2


def test_asr_gate_terminates_after_max_retries_without_infinite_loop(tmp_path: Path):
    calls = 0

    def bad_synth(text: str, lang: str, rate: float) -> Path:
        nonlocal calls
        calls += 1
        p = tmp_path / f"bad_{calls}.wav"
        _tone(p, 0.35)
        return p

    seg = SpokenSegment(lang="vi", text="bác sĩ", synth_text="bác sĩ", rate=0.96, pause_after_ms=150)
    out, report = synthesize_with_asr_gate(
        bad_synth,
        lambda _p, _lang: "x y z",
        seg,
        max_retries=2,
    )
    assert out.exists()
    assert calls == 3  # initial attempt + 2 retries
    assert report["passed"] is False
    assert report["attempts"] == 3


def test_to_kana_normalizes_whisper_japanese_dates_and_digits():
    from colab_lmm.server.asr_gate import _to_kana_for_compare
    from colab_lmm.server.guard_ja import MorphToken

    class StubAnalyzer:
        def tokenize(self, text: str):
            mapping = {
                "よん": [MorphToken("よん", "ヨン")],
                "よん月ついたちです。": [
                    MorphToken("よん", "ヨン"),
                    MorphToken("月", "ガツ"),
                    MorphToken("ついたち", "ツイタチ"),
                    MorphToken("です", "デス"),
                    MorphToken("。", ""),
                ],
            }
            return mapping.get(text, [MorphToken(text, text)])

    an = StubAnalyzer()
    assert _to_kana_for_compare("4", an) == "よん"
    assert _to_kana_for_compare("4月1日です。", an) == "よんがつついたちです。"


def test_vi_cer_detects_tone_mismatch():
    assert cer("bác sĩ", "bạc sĩ", keep_vi_tones=True) > 0.1
    assert cer("bác sĩ", "bác sĩ", keep_vi_tones=True) == 0.0
