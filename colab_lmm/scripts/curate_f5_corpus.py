"""Collect, clean, and cluster commercial-safe 3-region Vietnamese speech corpora for F5-TTS."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from colab_lmm.eval.license_audit import audit_manifest
from colab_lmm.server.asr_gate import cer


def _trim_and_check_audio(audio, sr: int):
    import numpy as np  # type: ignore[import-not-found]

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if peak < 0.02 or peak > 0.999:
        pass
    if peak == 0.0:
        return None
    nz = np.where(np.abs(arr) > max(0.01, 0.05 * peak))[0]
    if not len(nz):
        return None
    start = max(0, int(nz[0]) - int(0.02 * sr))
    end = min(len(arr), int(nz[-1]) + int(0.02 * sr))
    clipped = arr[start:end]
    rms = float(np.sqrt(np.mean(clipped ** 2))) if len(clipped) else 0.0
    if rms < 0.012:
        return None
    return clipped


def _estimate_f0_hz(wav_16k, sr: int = 16000) -> float:
    import torch  # type: ignore[import-not-found]
    import torchaudio  # type: ignore[import-not-found]

    ten = torch.tensor(wav_16k, dtype=torch.float32).unsqueeze(0)
    pitch = torchaudio.functional.detect_pitch_frequency(ten, sample_rate=sr).squeeze().numpy()
    valid = pitch[(pitch >= 65.0) & (pitch <= 350.0)]
    if len(valid) < 5:
        return 0.0
    import numpy as np  # type: ignore[import-not-found]

    return float(np.median(valid))


def _classify_gender_from_f0(f0: float) -> str:
    if 75.0 <= f0 <= 155.0:
        return "male"
    if 175.0 <= f0 <= 290.0:
        return "female"
    return "unknown"


def _normalize_region_label(label: str) -> str:
    low = label.lower()
    if any(k in low for k in ("north", "bac", "bắc", "0")):
        return "bac"
    if any(k in low for k in ("central", "trung", "hue", "huế", "1")):
        return "trung"
    if any(k in low for k in ("south", "nam", "2")):
        return "nam"
    return "unknown"


def _iter_hf_samples(sources: list[str], max_per_source: int):
    from datasets import Audio, load_dataset  # type: ignore[import-not-found]

    for src in sources:
        ok, violations = audit_manifest([src])
        if not ok:
            raise RuntimeError(f"License violation for {src}: {violations}")
        print(f"[collect] Streaming {src} (limit={max_per_source})...", flush=True)
        if src == "google/fleurs":
            ds = load_dataset(src, "vi_vn", split="train", streaming=True)
        else:
            ds = load_dataset(src, split="train", streaming=True)
        ds = ds.cast_column("audio", Audio(sampling_rate=24000))
        count = 0
        for row in ds:
            if count >= max_per_source:
                break
            audio_info = row.get("audio")
            if audio_info is None:
                continue
            if isinstance(audio_info, dict):
                arr = audio_info.get("array")
                sr = int(audio_info.get("sampling_rate") or 24000)
            elif hasattr(audio_info, "get_all_samples"):
                samples = audio_info.get_all_samples()
                arr = samples.data.mean(dim=0).cpu().numpy() if samples.data.ndim > 1 else samples.data.cpu().numpy()
                sr = int(samples.sample_rate)
            else:
                arr = audio_info["array"]
                sr = int(audio_info["sampling_rate"])
            txt = (
                row.get("transcription")
                or row.get("raw_text")
                or row.get("text")
                or row.get("normalized_text")
                or ""
            ).strip()
            if arr is None or not txt or len(txt) < 10 or len(txt) > 220:
                continue
            count += 1
            yield src, arr, sr, txt


def main(argv: list[str] | None = None) -> int:
    import numpy as np  # type: ignore[import-not-found]
    import soundfile as sf  # type: ignore[import-not-found]
    import soxr  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from speechbrain.inference.speaker import EncoderClassifier  # type: ignore[import-not-found]
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, pipeline  # type: ignore[import-not-found]

    parser = argparse.ArgumentParser(description="Curate clean commercial-safe 3-region VI corpus for F5-TTS")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["doof-ferb/fpt_fosd", "ngoctrinh1209/vietnamese-tts"],
    )
    parser.add_argument("--max-per-source", type=int, default=1800)
    parser.add_argument("--max-cer", type=float, default=0.04)
    parser.add_argument("--out-dir", type=Path, default=Path("/content/f5_corpus"))
    args = parser.parse_args(argv)

    ok, violations = audit_manifest(
        [
            *args.sources,
            "openai/whisper-large-v3-turbo",
            "thangquang09/wav2vec2-base-vi-accent-classification",
        ]
    )
    if not ok:
        raise RuntimeError(f"License violation: {violations}")

    wav_dir = args.out_dir / "wavs_24k"
    wav_dir.mkdir(parents=True, exist_ok=True)

    print("[collect] Loading Whisper-large-v3-turbo + Accent classifier + ECAPA-TDNN...", flush=True)
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-large-v3-turbo",
        torch_dtype=torch.float16,
        device="cuda:0",
    )
    acc_id = "thangquang09/wav2vec2-base-vi-accent-classification"
    acc_fe = AutoFeatureExtractor.from_pretrained(acc_id)
    acc_mod = AutoModelForAudioClassification.from_pretrained(acc_id).to("cuda:0").eval()
    id2label = getattr(acc_mod.config, "id2label", {0: "Northern", 1: "Central", 2: "Southern"})
    print(f"[collect] Accent labels: {id2label}", flush=True)

    ecapa = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        run_opts={"device": "cuda"},
    )

    kept_records: list[dict[str, Any]] = []
    # Online greedy cosine speaker clustering per (region, gender)
    clusters: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for src, raw_arr, sr, ref_txt in _iter_hf_samples(args.sources, args.max_per_source):
        clean = _trim_and_check_audio(raw_arr, sr)
        if clean is None:
            continue
        if sr != 24000:
            clean = soxr.resample(clean, sr, 24000)
        dur = len(clean) / 24000.0
        if not (2.4 <= dur <= 11.5):
            continue

        idx = len(kept_records)
        tmp_wav = wav_dir / f"cand_{idx:05d}.wav"
        sf.write(str(tmp_wav), clean, 24000, subtype="PCM_16")

        hyp = str(asr(str(tmp_wav), generate_kwargs={"language": "vi"}).get("text", "")).strip()
        err = cer(hyp, ref_txt, lang="vi", keep_vi_tones=True)
        if err > args.max_cer:
            tmp_wav.unlink(missing_ok=True)
            continue

        wav_16k = soxr.resample(clean, 24000, 16000)
        f0 = _estimate_f0_hz(wav_16k, 16000)
        gender = _classify_gender_from_f0(f0)
        if gender == "unknown":
            tmp_wav.unlink(missing_ok=True)
            continue

        # Accent classification
        inputs = acc_fe(wav_16k, sampling_rate=16000, return_tensors="pt", padding=True).to("cuda:0")
        with torch.inference_mode():
            logits = acc_mod(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        best_i = int(np.argmax(probs))
        best_prob = float(probs[best_i])
        region = _normalize_region_label(str(id2label.get(best_i, best_i)))
        if region == "unknown" or best_prob < 0.60:
            tmp_wav.unlink(missing_ok=True)
            continue

        # Speaker embedding
        ten = torch.tensor(wav_16k, dtype=torch.float32).unsqueeze(0)
        with torch.inference_mode():
            emb = ecapa.encode_batch(ten).squeeze().cpu().numpy()
        emb = emb / (np.linalg.norm(emb) + 1e-8)

        # Assign speaker cluster within (region, gender)
        bucket = clusters[(region, gender)]
        best_cid = -1
        best_sim = -1.0
        for cid, cl in enumerate(bucket):
            sim = float(np.dot(emb, cl["centroid"]))
            if sim > best_sim:
                best_sim = sim
                best_cid = cid
        if best_sim >= 0.72 and best_cid >= 0:
            cl = bucket[best_cid]
            n = cl["count"]
            new_c = cl["centroid"] * n + emb
            cl["centroid"] = new_c / (np.linalg.norm(new_c) + 1e-8)
            cl["count"] = n + 1
            cl["total_dur"] += dur
            cl["clips"].append(idx)
            spk_id = f"{region}_{gender}_{best_cid:02d}"
        else:
            cid = len(bucket)
            bucket.append({"centroid": emb, "count": 1, "total_dur": dur, "clips": [idx]})
            spk_id = f"{region}_{gender}_{cid:02d}"

        final_wav = wav_dir / f"{spk_id}_{idx:05d}.wav"
        tmp_wav.rename(final_wav)
        kept_records.append(
            {
                "id": idx,
                "source": src,
                "speaker_id": spk_id,
                "region": region,
                "gender": gender,
                "accent_conf": round(best_prob, 3),
                "f0_hz": round(f0, 1),
                "cer": round(err, 4),
                "dur": round(dur, 2),
                "text": hyp if err == 0.0 else ref_txt,
                "wav": str(final_wav),
            }
        )
        if len(kept_records) % 50 == 0:
            counts = {f"{r}_{g}": sum(c["count"] for c in lst) for (r, g), lst in clusters.items()}
            print(f"[collect] kept={len(kept_records)} | counts={counts}", flush=True)

    meta_path = args.out_dir / "corpus_metadata.jsonl"
    meta_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept_records) + "\n", encoding="utf-8")

    # Rank top speaker clusters per (region, gender)
    summary: dict[str, list[dict[str, Any]]] = {}
    for (region, gender), lst in sorted(clusters.items()):
        ranked = sorted(
            [
                {
                    "speaker_id": f"{region}_{gender}_{cid:02d}",
                    "clips": cl["count"],
                    "minutes": round(cl["total_dur"] / 60.0, 2),
                    "sample_indices": cl["clips"][:5],
                }
                for cid, cl in enumerate(lst)
                if cl["count"] >= 3
            ],
            key=lambda x: x["clips"],
            reverse=True,
        )[:5]
        summary[f"{region}_{gender}"] = ranked

    (args.out_dir / "speaker_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("OK: speaker summary:\n", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
