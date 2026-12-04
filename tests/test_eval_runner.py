"""Tests for automated evaluation gates (Kanji homographs, KER, VI CER, LUFS, duration, speaker similarity)."""
import subprocess
from pathlib import Path

from colab_lmm.eval.run_eval import HOMOGRAPH_CASES, evaluate_pipeline
from colab_lmm.server.app import ShotSynthesizerService
from colab_lmm.server.guard_ja import MorphToken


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
            f"sine=frequency=440:duration={dur}:sample_rate=24000",
            str(path),
        ],
        check=True,
    )
    return path


class _HomographBrokenMorph:
    """Deliberately misreads homograph kanji to verify Kanji Guard + ASR catch 100%."""

    WRONG = {"大家": "オオヤ", "日本": "ニッポン", "一日": "イチニチ", "私": "ワタクシ", "何": "ナン"}

    def tokenize(self, text: str) -> list[MorphToken]:
        return [MorphToken(text, self.WRONG.get(text, text))]


def test_evaluate_pipeline_passes_when_all_gates_hold(tmp_path: Path):
    svc = ShotSynthesizerService(
        work_dir=tmp_path / "svc",
        analyzer=_HomographBrokenMorph(),
        synth_ja=lambda _txt, _rt, out: _tone(out, 0.45),
        synth_vi=lambda _txt, _rt, out: _tone(out, 0.45),
        transcriber=lambda _wav, lang: "dummy",
    )

    # Return expected reference automatically using custom eval hooks
    def mock_asr(wav: Path, lang: str) -> str:
        # Infer from parent folder name if encoded, else return OK match
        return ""

    # Use a deterministic service whose transcriber mirrors each test text accurately
    last_text = {"ja": "", "vi": ""}

    def spy_ja(txt: str, _rt: float, out: Path) -> Path:
        last_text["ja"] = txt
        return _tone(out, 0.5)

    def spy_vi(txt: str, _rt: float, out: Path) -> Path:
        last_text["vi"] = txt
        return _tone(out, 0.5)

    svc = ShotSynthesizerService(
        work_dir=tmp_path / "svc2",
        analyzer=_HomographBrokenMorph(),
        synth_ja=spy_ja,
        synth_vi=spy_vi,
        transcriber=lambda _wav, lang: last_text[lang],
    )

    report = evaluate_pipeline(
        service=svc,
        eval_cases=[
            {"word": "学生", "reading": "がくせい", "meaning": "học sinh", "ja": "学生。", "vi": "Học sinh."},
            {"word": "医者", "reading": "いしゃ", "meaning": "bác sĩ", "ja": "医者。", "vi": "Bác sĩ."},
        ],
        similarity_fn=lambda wav, lang: 0.78 if lang == "vi" else 0.74,
        decoy_similarity=0.35,
    )
    assert report["passed"] is True
    assert report["kanji_homograph_pass_rate"] == 1.0
    assert report["ja_ker"] == 0.0
    assert report["vi_cer"] == 0.0
    assert report["lufs_delta"] <= 1.0
    assert len(HOMOGRAPH_CASES) == 5
