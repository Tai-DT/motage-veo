"""Curate clean Japanese SFT dataset anchored to teacher_ref.wav timbre & gated by kotoba-whisper."""
from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

from colab_lmm.eval.license_audit import audit_manifest
from colab_lmm.server.asr_gate import cer
from colab_lmm.server.guard_ja import FugashiAnalyzer, guard_ja_segment, katakana_to_hiragana
from motage.render.spoken import strip_ruby_markup


def main(argv: list[str] | None = None) -> int:
    import numpy as np  # type: ignore[import-not-found]
    import soundfile as sf  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]
    from speechbrain.inference.speaker import EncoderClassifier  # type: ignore[import-not-found]
    from transformers import pipeline  # type: ignore[import-not-found]

    parser = argparse.ArgumentParser(description="Build clean JA corpus distilled in teacher_ref.wav timbre")
    parser.add_argument("--base-tts", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--script-train-jsonl", type=Path, default=Path("/content/motage_repo/colab_lmm/data/script_train.jsonl"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path(os.environ.get("MOTAGE_CKPT_DIR", "/content/motage_ckpt")))
    parser.add_argument("--target-clips", type=int, default=260)
    args = parser.parse_args(argv)

    ok, violations = audit_manifest([args.base_tts, "kotoba-tech/kotoba-whisper-v2.0"])
    if not ok:
        raise RuntimeError(f"License violation: {violations}")

    meta = json.loads((args.ckpt_dir / "teacher_meta.json").read_text(encoding="utf-8"))
    ref_wav = Path(meta["teacher_ref_wav"])

    # Collect unique Japanese words and sentences from domain script dataset
    ja_items: list[tuple[str, str]] = []
    seen_txt: set[str] = set()
    for line in args.script_train_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        user_ctx = json.loads(rec["messages"][1]["content"])
        assistant_script = json.loads(rec["messages"][2]["content"])
        for idx, seg in enumerate(assistant_script.get("ja_segments", [])):
            raw_txt = seg["text"]
            plain = strip_ruby_markup(raw_txt)
            if not plain or plain in seen_txt or len(plain) < 2 or len(plain) > 36:
                continue
            seen_txt.add(plain)
            exp_w = user_ctx.get("word") if idx == 0 else None
            exp_r = user_ctx.get("reading") if idx == 0 else None
            ja_items.append((raw_txt, f"{exp_w or ''}|{exp_r or ''}"))
        if len(ja_items) >= args.target_clips * 2:
            break

    print(f"[curate_ja] Candidate Japanese phrases: {len(ja_items)}", flush=True)
    import importlib.util

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    use_dtype = torch.bfloat16 if (vram_gb >= 20.0 and torch.cuda.is_bf16_supported()) else torch.float16
    attn_impl = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa"
    analyzer = FugashiAnalyzer()
    tts = Qwen3TTSModel.from_pretrained(
        args.base_tts, device_map="cuda:0", dtype=use_dtype, attn_implementation=attn_impl
    )
    asr_ja = pipeline(
        "automatic-speech-recognition",
        model="kotoba-tech/kotoba-whisper-v2.0",
        torch_dtype=torch.float16,
        device="cuda:0",
    )
    ecapa = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": "cuda"})

    def _emb(p: Path):
        w, sr = sf.read(str(p))
        if w.ndim > 1:
            w = w.mean(axis=1)
        ten = torch.tensor(w, dtype=torch.float32).unsqueeze(0)
        if sr != 16000:
            import torchaudio  # type: ignore[import-not-found]
            ten = torchaudio.functional.resample(ten, sr, 16000)
        with torch.inference_mode():
            e = ecapa.encode_batch(ten).squeeze().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-8)

    ref_emb = _emb(ref_wav)
    ja_dir = args.ckpt_dir / "ja_sft"
    wav_dir = ja_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    accepted: list[dict] = []
    for i, (raw_txt, meta_hint) in enumerate(ja_items):
        exp_w, exp_r = meta_hint.split("|", 1)
        synth_txt, kana_ref, _ = guard_ja_segment(
            raw_txt, analyzer, expected_word=exp_w or None, expected_reading=exp_r or None
        )
        wavs, sr = tts.generate_voice_clone(
            text=synth_txt,
            language="Japanese",
            ref_audio=str(ref_wav),
            x_vector_only_mode=True,
        )
        out_wav = wav_dir / f"ja_{i:04d}.wav"
        sf.write(str(out_wav), wavs[0], sr, subtype="PCM_16")
        dur = len(wavs[0]) / float(sr)
        if not (0.45 <= dur <= 10.0):
            out_wav.unlink(missing_ok=True)
            continue

        hyp = str(asr_ja(str(out_wav)).get("text", "")).strip()
        hyp_kana = "".join(katakana_to_hiragana(t.reading_kana or t.surface) for t in analyzer.tokenize(hyp))
        err = cer(hyp_kana, kana_ref or synth_txt, lang="ja")
        if err > 0.02:
            out_wav.unlink(missing_ok=True)
            continue

        sim = float(np.dot(ref_emb, _emb(out_wav)))
        accepted.append({
            "audio": str(out_wav),
            "text": synth_txt,
            "ref_audio": str(ref_wav),
            "sim": sim,
        })
        if len(accepted) % 15 == 0:
            print(f"[curate_ja] accepted {len(accepted)} (scanned {i+1}/{len(ja_items)}, last cos_sim={sim:.3f})", flush=True)
        if len(accepted) >= int(args.target_clips * 1.2):
            break

    if not accepted:
        raise RuntimeError("No Japanese utterances passed kotoba-whisper KER<=0.02 filter!")

    # Keep highest speaker-consistent subset above median similarity
    med_sim = statistics.median(x["sim"] for x in accepted)
    filtered = [x for x in accepted if x["sim"] >= med_sim][: args.target_clips]
    if len(filtered) < min(60, len(accepted)):
        accepted.sort(key=lambda x: x["sim"], reverse=True)
        filtered = accepted[: args.target_clips]

    raw_jsonl = ja_dir / "train_raw.jsonl"
    raw_jsonl.write_text(
        "\n".join(json.dumps({"audio": x["audio"], "text": x["text"], "ref_audio": x["ref_audio"]}, ensure_ascii=False) for x in filtered) + "\n",
        encoding="utf-8",
    )
    print(f"OK: curated {len(filtered)} JA clips (median cos_sim={med_sim:.3f}) -> {raw_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
