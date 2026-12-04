"""Tests for ShotSynthesizerService orchestration (Layer 1 -> Guard -> TTS -> Stitcher -> ASR Gate)."""
from __future__ import annotations

import subprocess
from pathlib import Path

from colab_lmm.server.app import ShotSynthesizerService
from colab_lmm.server.guard_ja import MorphToken
from motage.render.spoken import ShotContext, SpokenScript, SpokenSegment


def _tone(path: Path, dur: float = 0.45) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=480:duration={dur}:sample_rate=24000",
            str(path),
        ],
        check=True,
    )
    return path


class _FakeMorph:
    def tokenize(self, text: str) -> list[MorphToken]:
        if text == "大家":
            return [MorphToken("大家", "オオヤ")]
        return [MorphToken(text, text)]


def test_service_synthesizes_ja_and_vi_sharing_rewritten_script_with_guard_and_asr(tmp_path: Path):
    rewrite_calls = 0

    def fake_rewriter(ctx: ShotContext) -> SpokenScript:
        nonlocal rewrite_calls
        rewrite_calls += 1
        return SpokenScript(
            shot_id=ctx.shot_id,
            ja_segments=[
                SpokenSegment(lang="ja", text="大家", synth_text="大家", reading_kana="たいか", rate=0.9, pause_after_ms=200),
            ],
            vi_segments=[
                SpokenSegment(lang="vi", text="Nghĩa là bậc thầy.", synth_text="Nghĩa là bậc thầy.", rate=0.96, pause_after_ms=120),
            ],
        )

    ja_inputs: list[str] = []
    vi_inputs: list[str] = []

    def fake_ja(text: str, rate: float, out_wav: Path) -> Path:
        ja_inputs.append(text)
        return _tone(out_wav, 0.5)

    def fake_vi(text: str, rate: float, out_wav: Path) -> Path:
        vi_inputs.append(text)
        return _tone(out_wav, 0.5)

    def fake_asr(_wav: Path, lang: str) -> str:
        return "たいか" if lang == "ja" else "Nghĩa là bậc thầy"

    svc = ShotSynthesizerService(
        work_dir=tmp_path / "work",
        rewriter=fake_rewriter,
        analyzer=_FakeMorph(),
        synth_ja=fake_ja,
        synth_vi=fake_vi,
        transcriber=fake_asr,
    )

    ctx = ShotContext(
        shot_id="s_homograph",
        target_duration_sec=8.0,
        word="大家",
        reading="たいか",
        meaning="bậc thầy",
        voiceover={"ja": "大家。", "vi": "bậc thầy."},
    )

    ja_wav, ja_meta = svc.synth_track(text="大家。", lang="ja", context=ctx)
    assert ja_wav.exists()
    assert ja_inputs == ["たいか"]  # guarded away from オオヤ
    assert ja_meta["kana_guarded"] is True
    assert ja_meta["asr_passed"] is True
    assert -18.5 <= ja_meta["lufs"] <= -13.5

    vi_wav, vi_meta = svc.synth_track(text="bậc thầy.", lang="vi", context=ctx)
    assert vi_wav.exists()
    assert vi_inputs == ["Nghĩa là bậc thầy."]
    assert vi_meta["asr_passed"] is True
    assert rewrite_calls == 1  # shared cached Layer-1 rewrite for same ShotContext!
