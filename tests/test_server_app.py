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


def test_synthesize_batch_manifest_matches_colab_tts_cache_keys(tmp_project, tmp_path: Path):
    import json
    from colab_lmm.scripts.synth_project_via_colab import build_project_tts_manifest
    from colab_lmm.server.app import synthesize_batch_manifest
    from motage.project import save as save_project
    from motage.schema import Overlay, Shot, Take
    from .conftest import make_clip

    p = tmp_project(language={"voice": ["ja", "vi"], "subtitles": ["ja", "vi"], "furigana": True})
    clip = make_clip(p.dir / "shots/s01/take_1.mp4", seconds=2, audio=False)
    p.shots = [
        Shot(
            id="s01",
            prompt="x",
            duration=8.0,
            voiceover={"ja": "学生。私は学生です。", "vi": "Học sinh. Tôi là sinh viên."},
            overlay=Overlay(kind="word_card", word="学生", reading="がくせい", meaning="học sinh"),
            state="selected",
            selected=0,
            takes=[Take(file=str(clip.relative_to(p.dir)))],
        )
    ]
    save_project(p)

    items = build_project_tts_manifest(p.id, projects_root=p.dir.parent)
    assert len(items) == 2
    assert {i["lang"] for i in items} == {"ja", "vi"}

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")

    svc = ShotSynthesizerService(
        work_dir=tmp_path / "work",
        analyzer=_FakeMorph(),
        synth_ja=lambda _t, _r, out: _tone(out, 0.5),
        synth_vi=lambda _t, _r, out: _tone(out, 0.5),
        transcriber=lambda _w, lang: "がくせいわたしはがくせいです" if lang == "ja" else "Nghĩa là học sinh. Ví dụ: tôi là sinh viên.",
    )
    out_dir = tmp_path / "tts_cache"
    report_path = synthesize_batch_manifest(svc, manifest, out_dir)
    assert report_path.exists()
    for item in items:
        assert (out_dir / item["filename"]).exists()


def test_curated_voice_profiles_resolve_and_forward(tmp_path: Path):
    from colab_lmm.server.app import resolve_voice_profile
    from motage.render.tts import resolve_vi_voice_ref

    for profile in ("cute_female_2_blend", "warm_male_1_blend"):
        srv_ref = resolve_voice_profile(profile)
        tts_ref = resolve_vi_voice_ref(profile)
        assert srv_ref is not None and srv_ref.exists()
        assert tts_ref == srv_ref

    seen_profiles: list[str | None] = []

    def fake_vi(_text: str, _rate: float, out_wav: Path, voice_profile: str | None = None) -> Path:
        seen_profiles.append(voice_profile)
        return _tone(out_wav, 0.5)

    svc = ShotSynthesizerService(
        work_dir=tmp_path / "work",
        analyzer=_FakeMorph(),
        synth_ja=lambda _t, _r, out: _tone(out, 0.5),
        synth_vi=fake_vi,
        transcriber=lambda _w, _l: "Xin chào.",
    )
    wav, meta = svc.synth_track(text="Xin chào.", lang="vi", voice_profile="warm_male_1_blend")
    assert wav.exists()
    assert meta["asr_passed"] is True
    assert seen_profiles == ["warm_male_1_blend"]
