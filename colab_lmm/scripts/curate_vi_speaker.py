"""Select one studio-clean commercial speaker from pnnbao-ump/VieNeu-TTS-140h (Apache 2.0)."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from colab_lmm.eval.license_audit import audit_manifest


def _pick_key(row: dict, candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in row and row[c] is not None:
            return c
    return None


def main(argv: list[str] | None = None) -> int:
    import numpy as np  # type: ignore[import-not-found]
    import soundfile as sf  # type: ignore[import-not-found]
    from datasets import Audio, load_dataset  # type: ignore[import-not-found]

    parser = argparse.ArgumentParser(description="Curate single teacher voice from VieNeu-TTS-140h (Apache 2.0)")
    parser.add_argument("--dataset", default="pnnbao-ump/VieNeu-TTS-140h")
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("MOTAGE_CKPT_DIR", "/content/motage_ckpt")))
    parser.add_argument("--max-scan", type=int, default=6000)
    parser.add_argument("--min-clips", type=int, default=120)
    parser.add_argument("--max-clips", type=int, default=260)
    args = parser.parse_args(argv)

    ok, violations = audit_manifest([args.dataset])
    if not ok:
        raise RuntimeError(f"License violation: {violations}")

    print(f"[curate_vi] Streaming {args.dataset} (Apache 2.0)...", flush=True)
    ds = load_dataset(args.dataset, split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=24000))

    per_speaker: dict[str, list[dict]] = defaultdict(list)
    spk_key = None
    txt_key = None

    for idx, row in enumerate(ds):
        if idx >= args.max_scan:
            break
        if spk_key is None:
            spk_key = _pick_key(row, ("speaker", "speaker_id", "voice", "voice_id", "client_id")) or "__single__"
            txt_key = _pick_key(row, ("text", "transcription", "sentence", "normalized_text"))
            print(f"[curate_vi] Detected columns -> keys={list(row.keys())}, spk={spk_key}, txt={txt_key}", flush=True)
            if txt_key is None:
                raise KeyError(f"Could not find text column in {list(row.keys())}")

        spk = str(row.get(spk_key, "speaker_0"))
        text = str(row.get(txt_key, "")).strip()
        audio_info = row["audio"]
        samples = np.asarray(audio_info["array"], dtype=np.float32)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        dur = len(samples) / 24000.0
        peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
        rms = float(np.sqrt(np.mean(samples**2))) if len(samples) else 0.0
        if not (2.8 <= dur <= 12.0) or not (12 <= len(text) <= 180) or peak >= 0.99 or rms < 0.015:
            continue

        # Simple SNR proxy: top-10% frame RMS over noise-floor bottom-10% frame RMS
        frame_len = 480
        n_frames = len(samples) // frame_len
        if n_frames < 10:
            continue
        frames = np.sqrt(np.mean(samples[: n_frames * frame_len].reshape(n_frames, frame_len) ** 2, axis=1) + 1e-10)
        snr_proxy = float(np.percentile(frames, 90) / (np.percentile(frames, 10) + 1e-6))

        if len(per_speaker[spk]) < args.max_clips:
            per_speaker[spk].append({"samples": samples, "text": text, "dur": dur, "snr": snr_proxy})

    # Choose clean speaker with >= min_clips and best median SNR * duration stability
    candidates = [(k, v) for k, v in per_speaker.items() if len(v) >= min(args.min_clips, max(len(x) for x in per_speaker.values()))]
    if not candidates:
        raise RuntimeError("No valid speaker found in scanned subset!")
    candidates.sort(key=lambda kv: (len(kv[1]) >= args.min_clips, float(np.median([x["snr"] for x in kv[1]]))), reverse=True)
    best_spk, clips = candidates[0]
    clips.sort(key=lambda x: x["snr"], reverse=True)
    clips = clips[: args.max_clips]

    spk_dir = args.out_dir / "vi_speaker"
    raw_dir = spk_dir / "raw_audio"
    raw_dir.mkdir(parents=True, exist_ok=True)
    decoy_dir = args.out_dir / "decoys"
    decoy_dir.mkdir(parents=True, exist_ok=True)

    meta_lines: list[str] = []
    ref_candidates: list[tuple[float, Path, str]] = []
    for i, item in enumerate(clips):
        fname = f"vi_{i:04d}.wav"
        wav_path = raw_dir / fname
        sf.write(str(wav_path), item["samples"], 24000, subtype="PCM_16")
        clean_txt = item["text"].replace("|", " ").replace("\n", " ").strip()
        meta_lines.append(f"{fname}|{clean_txt}")
        if 7.0 <= item["dur"] <= 11.5:
            ref_candidates.append((item["snr"], wav_path, clean_txt))

    (spk_dir / "metadata.csv").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    # Select canonical teacher_ref.wav (7-11.5s clearest sample, or longest clean clip)
    if ref_candidates:
        ref_candidates.sort(reverse=True)
        _, src_ref, ref_txt = ref_candidates[0]
    else:
        src_ref = raw_dir / "vi_0000.wav"
        ref_txt = clips[0]["text"]
    teacher_ref = args.out_dir / "teacher_ref.wav"
    teacher_ref.write_bytes(src_ref.read_bytes())

    decoy_wavs: list[str] = []
    for k, d_clips in candidates[1:4]:
        d_path = decoy_dir / f"decoy_{k}.wav"
        sf.write(str(d_path), d_clips[0]["samples"], 24000, subtype="PCM_16")
        decoy_wavs.append(str(d_path))

    meta = {
        "dataset": args.dataset,
        "selected_speaker": best_spk,
        "num_clips": len(clips),
        "total_minutes": round(sum(c["dur"] for c in clips) / 60.0, 2),
        "teacher_ref_wav": str(teacher_ref),
        "teacher_ref_text": ref_txt,
        "decoy_wavs": decoy_wavs,
        "ja_speaker_name": "noryokudo_teacher",
    }
    (args.out_dir / "teacher_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"OK: curated speaker={best_spk} clips={len(clips)} ({meta['total_minutes']} min) -> {teacher_ref}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
