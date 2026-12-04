"""Automated acceptance evaluation suite for bilingual VI+JA LMM + dual-engine TTS."""
from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path
from typing import Any, Callable

from colab_lmm.eval.license_audit import DEFAULT_STACK_IDS, audit_manifest
from colab_lmm.server.app import ShotSynthesizerService
from colab_lmm.server.asr_gate import _normalize_text, _to_kana_for_compare, cer
from colab_lmm.server.guard_ja import guard_ja_segment
from colab_lmm.server.stitcher import _ffprobe_duration
from motage.render.spoken import GAP_SEC, LEAD_SEC, TAIL_SEC, ShotContext

HOMOGRAPH_CASES: list[tuple[str, str]] = [
    ("大家", "たいか"),
    ("日本", "にほん"),
    ("一日", "ついたち"),
    ("私", "わたし"),
    ("何", "なに"),
]

_HOMOGRAPH_SURFACE_ALIASES: dict[tuple[str, str], set[str]] = {
    ("一日", "ついたち"): {"1日"},
}

N5_L01_KEYWORDS: list[dict[str, str]] = [
    {"word": "学生", "reading": "がくせい", "meaning": "học sinh, sinh viên", "ja": "学生。私[わたし]は学生[がくせい]です。", "vi": "Học sinh, sinh viên. Tôi là sinh viên."},
    {"word": "医者", "reading": "いしゃ", "meaning": "bác sĩ", "ja": "医者。父[ちち]は医者[いしゃ]です。", "vi": "Bác sĩ. Cha tôi là bác sĩ."},
    {"word": "あなた", "reading": "あなた", "meaning": "bạn, anh, chị", "ja": "あなた。あなたは学生[がくせい]ですか。", "vi": "Bạn, anh, chị. Bạn là sinh viên phải không?"},
    {"word": "いいえ", "reading": "いいえ", "meaning": "không", "ja": "いいえ。いいえ、違[ちが]います。", "vi": "Không. Không, không phải đâu."},
    {"word": "はい", "reading": "はい", "meaning": "vâng, dạ", "ja": "はい。はい、そうです。", "vi": "Vâng, dạ. Vâng, đúng rồi."},
]


def evaluate_pipeline(
    *,
    service: ShotSynthesizerService,
    eval_cases: list[dict[str, str]] | None = None,
    similarity_fn: Callable[[Path, str], float] | None = None,
    decoy_similarity: float = 0.0,
) -> dict[str, Any]:
    """Run all 6 quantitative quality gates against a ShotSynthesizerService instance."""
    cases = eval_cases or N5_L01_KEYWORDS

    # 1. Homograph Kanji Guard check
    homograph_ok = 0
    for word, reading in HOMOGRAPH_CASES:
        assert service.analyzer is not None
        synth_txt, kana, _ = guard_ja_segment(
            word, service.analyzer, expected_word=word, expected_reading=reading
        )
        ctx = ShotContext(shot_id=f"hg_{word}", target_duration_sec=8.0, word=word, reading=reading, voiceover={"ja": synth_txt})
        wav, _meta = service.synth_track(text=synth_txt, lang="ja", context=ctx)
        hyp = service.transcriber(wav, "ja")
        hyp_kana = _to_kana_for_compare(hyp, service.analyzer, overrides={word: reading})
        aliases = _HOMOGRAPH_SURFACE_ALIASES.get((word, reading), set())
        surface_ok = _normalize_text(hyp, lang="ja") in aliases
        if kana == reading and (cer(hyp_kana, reading, lang="ja") <= 0.05 or surface_ok):
            homograph_ok += 1
    homograph_pass_rate = homograph_ok / len(HOMOGRAPH_CASES)

    # 2-6. Pronunciation, duration fit, loudness parity, speaker similarity across eval cases
    ja_kers: list[float] = []
    vi_cers: list[float] = []
    lufs_ja: list[float] = []
    lufs_vi: list[float] = []
    sim_ja: list[float] = []
    sim_vi: list[float] = []
    duration_fits = 0

    for idx, case in enumerate(cases):
        ctx = ShotContext(
            shot_id=f"eval_{idx:02d}",
            target_duration_sec=8.0,
            word=case.get("word"),
            reading=case.get("reading"),
            meaning=case.get("meaning"),
            voiceover={"ja": case["ja"], "vi": case["vi"]},
        )
        ja_wav, ja_meta = service.synth_track(text=case["ja"], lang="ja", context=ctx)
        vi_wav, vi_meta = service.synth_track(text=case["vi"], lang="vi", context=ctx)

        ja_kers.append(float(ja_meta["asr_max_err"]))
        vi_cers.append(float(vi_meta["asr_max_err"]))
        lufs_ja.append(float(ja_meta["lufs"]))
        lufs_vi.append(float(vi_meta["lufs"]))

        dur_total = _ffprobe_duration(ja_wav) + GAP_SEC + _ffprobe_duration(vi_wav) + LEAD_SEC + TAIL_SEC
        if dur_total <= 8.05:
            duration_fits += 1

        if similarity_fn is not None:
            sim_ja.append(float(similarity_fn(ja_wav, "ja")))
            sim_vi.append(float(similarity_fn(vi_wav, "vi")))

    mean_ja_ker = round(statistics.fmean(ja_kers), 4)
    mean_vi_cer = round(statistics.fmean(vi_cers), 4)
    lufs_delta = round(abs(statistics.fmean(lufs_vi) - statistics.fmean(lufs_ja)), 2)
    duration_rate = round(duration_fits / len(cases), 4)
    mean_sim_ja = round(statistics.fmean(sim_ja), 4) if sim_ja else 1.0
    mean_sim_vi = round(statistics.fmean(sim_vi), 4) if sim_vi else 1.0
    license_ok, violations = audit_manifest(DEFAULT_STACK_IDS)

    passed = (
        homograph_pass_rate == 1.0
        and mean_ja_ker <= 0.01
        and mean_vi_cer <= 0.03
        and duration_rate == 1.0
        and lufs_delta <= 1.0
        and mean_sim_ja > decoy_similarity
        and mean_sim_vi > decoy_similarity
        and license_ok
    )
    return {
        "passed": passed,
        "kanji_homograph_pass_rate": homograph_pass_rate,
        "ja_ker": mean_ja_ker,
        "vi_cer": mean_vi_cer,
        "duration_fit_rate": duration_rate,
        "lufs_delta": lufs_delta,
        "speaker_sim_ja": mean_sim_ja,
        "speaker_sim_vi": mean_sim_vi,
        "decoy_similarity": decoy_similarity,
        "license_ok": license_ok,
        "license_violations": violations,
        "cases_evaluated": len(cases),
    }


def _load_ecapa_similarity(teacher_ref_wav: Path, decoy_wavs: list[Path]) -> tuple[Callable[[Path, str], float], float]:
    import numpy as np  # type: ignore[import-not-found]
    import soundfile as sf  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from speechbrain.inference.speaker import EncoderClassifier  # type: ignore[import-not-found]

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    ecapa_dev = "cuda" if vram_gb >= 20.0 else "cpu"
    clf = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": ecapa_dev})

    def _emb(p: Path):
        wav, sr = sf.read(str(p))
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        ten = torch.tensor(wav, dtype=torch.float32).unsqueeze(0)
        if sr != 16000:
            import torchaudio  # type: ignore[import-not-found]
            ten = torchaudio.functional.resample(ten, sr, 16000)
        with torch.inference_mode():
            e = clf.encode_batch(ten).squeeze().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-8)

    ref_e = _emb(teacher_ref_wav)
    decoy_scores = [float(np.dot(ref_e, _emb(d))) for d in decoy_wavs] if decoy_wavs else [0.35]
    decoy_mean = float(statistics.fmean(decoy_scores))

    def _sim(wav: Path, _lang: str) -> float:
        return float(np.dot(ref_e, _emb(wav)))

    return _sim, decoy_mean


def main(argv: list[str] | None = None) -> int:
    from colab_lmm.server.app import ColabModelRuntime

    parser = argparse.ArgumentParser(description="Run full Colab LMM+TTS evaluation gates")
    parser.add_argument("--checkpoints", type=Path, default=Path(os.environ.get("MOTAGE_CKPT_DIR", "/content/motage_ckpt")))
    parser.add_argument("--eval-jsonl", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("/content/motage_ckpt/eval_report.json"))
    args = parser.parse_args(argv)

    svc = ColabModelRuntime(args.checkpoints).load()
    meta = json.loads((args.checkpoints / "teacher_meta.json").read_text(encoding="utf-8"))
    ref_wav = Path(meta["teacher_ref_wav"])
    decoy_wavs = [Path(p) for p in meta.get("decoy_wavs", []) if Path(p).exists()]
    sim_fn, decoy_mean = _load_ecapa_similarity(ref_wav, decoy_wavs)

    cases = list(N5_L01_KEYWORDS)
    if args.eval_jsonl and args.eval_jsonl.exists():
        for line in args.eval_jsonl.read_text(encoding="utf-8").splitlines()[:20]:
            if not line.strip():
                continue
            rec = json.loads(line)
            user_ctx = json.loads(rec["messages"][1]["content"])
            cases.append({
                "word": user_ctx.get("word") or "",
                "reading": user_ctx.get("reading") or "",
                "meaning": user_ctx.get("meaning") or "",
                "ja": user_ctx["voiceover"].get("ja", ""),
                "vi": user_ctx["voiceover"].get("vi", ""),
            })

    report = evaluate_pipeline(service=svc, eval_cases=cases, similarity_fn=sim_fn, decoy_similarity=decoy_mean)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
