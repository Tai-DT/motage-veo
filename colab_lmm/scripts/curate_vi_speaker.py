"""Curate single-speaker Vietnamese JLPT teacher corpus using public Apache 2.0 VieNeu-TTS-v3-Turbo."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from colab_lmm.eval.license_audit import audit_manifest
from colab_lmm.server.asr_gate import cer


def _collect_teacher_texts(script_train_jsonl: Path, target_count: int) -> list[str]:
    texts: list[str] = []
    seen: set[str] = set()
    rows = [json.loads(ln) for ln in script_train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Include standalone JLPT utterances plus paired two-sentence clips (~6-10s) for teacher_ref.wav
    for rec in rows:
        asst = json.loads(rec["messages"][2]["content"])
        for seg in asst.get("vi_segments", []):
            txt = seg["text"].strip()
            if 15 <= len(txt) <= 180 and txt not in seen:
                seen.add(txt)
                texts.append(txt)
        if len(texts) >= target_count:
            break

    # Add 12 rich 7-10s pedagogical anchor candidates near the top
    anchor_lines = [
        "Xin chào các bạn, hôm nay chúng ta cùng học năm từ vựng tiếng Nhật trình độ Nờ năm thật chậm và rõ ràng nhé.",
        "Khi gặp từ Hán mới, hãy nghe kỹ từ gốc trước, nghỉ một nhịp ngắn, rồi luyện đọc theo câu ví dụ hoàn chỉnh.",
        "Chú ý phát âm rõ nguyên âm dài và âm ngắt để người Nhật nghe hiểu ngay từ lần đầu giao tiếp hằng ngày.",
        "Nghĩa là học sinh, hay sinh viên. Ví dụ: tôi là sinh viên năm nhất và đang tự học tiếng Nhật mỗi ngày.",
    ]
    for line in reversed(anchor_lines):
        if line not in seen:
            texts.insert(0, line)
            seen.add(line)
    return texts[: target_count + 8]


def main(argv: list[str] | None = None) -> int:
    import numpy as np  # type: ignore[import-not-found]
    import soundfile as sf  # type: ignore[import-not-found]
    import soxr  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from transformers import pipeline  # type: ignore[import-not-found]
    from vieneu import Vieneu  # type: ignore[import-not-found]

    parser = argparse.ArgumentParser(description="Curate single-speaker VI teacher dataset (Apache 2.0)")
    parser.add_argument("--model-id", default="pnnbao-ump/VieNeu-TTS-v3-Turbo")
    parser.add_argument("--preset", default="Ngọc Huyền")
    parser.add_argument("--script-train-jsonl", type=Path, default=Path("/content/motage_repo/colab_lmm/data/script_train.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("MOTAGE_CKPT_DIR", "/content/motage_ckpt")))
    parser.add_argument("--target-clips", type=int, default=180)
    args = parser.parse_args(argv)

    ok, violations = audit_manifest([args.model_id, "openai/whisper-large-v3-turbo"])
    if not ok:
        raise RuntimeError(f"License violation: {violations}")

    texts = _collect_teacher_texts(args.script_train_jsonl, args.target_clips + 40)
    print(f"[curate_vi] Initializing Vieneu(mode='v3turbo') preset={args.preset!r} for {len(texts)} lines...", flush=True)
    tts = Vieneu(mode="v3turbo")
    voice = tts.get_preset_voice(args.preset)
    sr_out = getattr(tts, "sample_rate", 48000)

    asr_vi = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-large-v3-turbo",
        torch_dtype=torch.float16,
        device="cuda:0",
    )

    spk_dir = args.out_dir / "vi_speaker"
    raw_dir = spk_dir / "raw_audio"
    raw_dir.mkdir(parents=True, exist_ok=True)
    decoy_dir = args.out_dir / "decoys"
    decoy_dir.mkdir(parents=True, exist_ok=True)

    kept: list[tuple[str, str, float]] = []
    meta_lines: list[str] = []

    for idx, txt in enumerate(texts):
        audio = np.asarray(tts.infer(text=txt, voice=voice, denoise=True), dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr_out != 24000:
            audio = soxr.resample(audio, sr_out, 24000)
        dur = len(audio) / 24000.0
        if not (2.2 <= dur <= 14.0):
            continue

        fname = f"vi_{len(kept):04d}.wav"
        wav_path = raw_dir / fname
        sf.write(str(wav_path), audio, 24000, subtype="PCM_16")

        hyp = str(asr_vi(str(wav_path), generate_kwargs={"language": "vi"}).get("text", "")).strip()
        err = cer(hyp, txt, lang="vi", keep_vi_tones=True)
        if err > 0.04:
            wav_path.unlink(missing_ok=True)
            continue

        clean_txt = txt.replace("|", " ").replace("\n", " ").strip()
        meta_lines.append(f"{fname}|{clean_txt}")
        kept.append((fname, clean_txt, dur))
        if len(kept) % 25 == 0:
            print(f"[curate_vi] accepted {len(kept)}/{args.target_clips} (last CER={err:.3f}, dur={dur:.2f}s)", flush=True)
        if len(kept) >= args.target_clips:
            break

    if len(kept) < 50:
        raise RuntimeError(f"Only kept {len(kept)} clean VI clips; expected >= 50")

    (spk_dir / "metadata.csv").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    # Pick clearest 6.5-10.5s sample for canonical teacher_ref.wav
    ref_candidates = [(dur, fname, txt) for fname, txt, dur in kept if 6.0 <= dur <= 10.5]
    if ref_candidates:
        ref_candidates.sort(reverse=True)
        _, ref_fname, ref_txt = ref_candidates[0]
    else:
        kept_sorted = sorted(kept, key=lambda x: x[2], reverse=True)
        ref_fname, ref_txt, _ = kept_sorted[0]

    teacher_ref = args.out_dir / "teacher_ref.wav"
    teacher_ref.write_bytes((raw_dir / ref_fname).read_bytes())

    # Same-gender Apache-2.0 decoy samples for ECAPA cosine separation benchmark
    decoy_wavs: list[str] = []
    for decoy_name in ("Trúc Ly", "Mai Anh", "Đoan Trang"):
        try:
            dv = tts.get_preset_voice(decoy_name)
            da = np.asarray(
                tts.infer(text="Xin chào, hôm nay chúng ta cùng luyện phát âm tiếng Nhật thật rõ nhé.", voice=dv, denoise=True),
                dtype=np.float32,
            )
            if sr_out != 24000:
                da = soxr.resample(da, sr_out, 24000)
            dp = decoy_dir / f"decoy_{len(decoy_wavs)}.wav"
            sf.write(str(dp), da, 24000, subtype="PCM_16")
            decoy_wavs.append(str(dp))
        except Exception:
            pass

    meta = {
        "model": args.model_id,
        "preset": args.preset,
        "selected_speaker": f"v3turbo:{args.preset}",
        "num_clips": len(kept),
        "total_minutes": round(sum(x[2] for x in kept) / 60.0, 2),
        "teacher_ref_wav": str(teacher_ref),
        "teacher_ref_text": ref_txt,
        "decoy_wavs": decoy_wavs,
        "ja_speaker_name": "noryokudo_teacher",
        "vi_voice_name": "noryokudo_teacher",
    }
    (args.out_dir / "teacher_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"OK: curated {len(kept)} clips ({meta['total_minutes']} min) -> {teacher_ref}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
