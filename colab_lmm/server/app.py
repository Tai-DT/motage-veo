"""Colab FastAPI server and pure-Python ShotSynthesizerService orchestrator."""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import os
import shutil
from pathlib import Path
from typing import Any, Callable

from motage.render.spoken import (
    ShotContext,
    SpokenScript,
    SpokenSegment,
    compact_script_to_budget,
    compute_vo_budget,
    fallback_rule_script,
    normalize_vi_for_speech,
)
from .asr_gate import synthesize_with_asr_gate
from .guard_ja import FugashiAnalyzer, MorphAnalyzer, guard_ja_segment
from .stitcher import measure_lufs, stitch_wavs

RewriterFn = Callable[[ShotContext], SpokenScript]
SynthEngineFn = Callable[..., Path]
TranscriberFn = Callable[[Path, str], str]

DEFAULT_VI_VOICE_PROFILE = "cute_female_2_blend"


def resolve_voice_profile(profile: str | None, checkpoint_root: Path | None = None) -> Path | None:
    """Resolve a curated voice profile name (e.g. cute_female_2_blend) to its WAV reference."""
    name = (profile or "").strip()
    if not name:
        return None
    candidates: list[Path] = []
    if checkpoint_root is not None:
        candidates.append(checkpoint_root / "voices" / f"{name}.wav")
    candidates.append(Path(__file__).resolve().parents[1] / "voices" / f"{name}.wav")
    for path in candidates:
        if path.exists():
            return path
    return None


class ShotSynthesizerService:
    """Orchestrates Layer 1 rewriter + Kanji guard + dual TTS engines + stitcher + ASR gate."""

    def __init__(
        self,
        *,
        work_dir: Path,
        rewriter: RewriterFn | None = None,
        analyzer: MorphAnalyzer | None = None,
        synth_ja: SynthEngineFn,
        synth_vi: SynthEngineFn,
        transcriber: TranscriberFn,
        max_asr_retries: int = 2,
    ) -> None:
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.rewriter = rewriter or fallback_rule_script
        self.analyzer = analyzer
        self.synth_ja = synth_ja
        self.synth_vi = synth_vi
        self.transcriber = transcriber
        self.max_asr_retries = max_asr_retries
        self._script_cache: dict[str, SpokenScript] = {}

    def _get_script(self, ctx: ShotContext) -> SpokenScript:
        key = hashlib.sha1(json.dumps(ctx.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()[:16]
        cached = self._script_cache.get(key)
        if cached is not None:
            return cached
        raw = self.rewriter(ctx)
        num_tracks = int(bool(raw.ja_segments)) + int(bool(raw.vi_segments))
        budget = compute_vo_budget(ctx.target_duration_sec, max(1, num_tracks))
        compacted = compact_script_to_budget(raw, budget_sec=budget)
        self._script_cache[key] = compacted
        return compacted

    def synth_track(
        self,
        *,
        text: str,
        lang: str,
        context: ShotContext | None = None,
        rate: str = "+0%",
        voice_profile: str | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        if lang not in ("ja", "vi"):
            raise ValueError(f"Unsupported bilingual TTS language: {lang!r}")

        ctx = context or ShotContext(
            shot_id="adhoc",
            target_duration_sec=8.0,
            voiceover={lang: text},
        )
        script = self._get_script(ctx)
        segments = script.ja_segments if lang == "ja" else script.vi_segments
        if not segments:
            clean = text if lang == "ja" else normalize_vi_for_speech(text)
            segments = [SpokenSegment(lang=lang, text=clean, synth_text=clean, rate=0.94, pause_after_ms=150)]

        rate_mult = 1.0
        if rate.endswith("%") and len(rate) > 1:
            try:
                rate_mult = max(0.75, min(1.25, 1.0 + int(rate[:-1]) / 100.0))
            except ValueError:
                rate_mult = 1.0

        key_payload: dict[str, Any] = {"lang": lang, "rate": rate, "ctx": ctx.model_dump(mode="json")}
        if voice_profile:
            key_payload["voice_profile"] = voice_profile
        req_key = hashlib.sha1(
            json.dumps(
                key_payload,
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()[:16]
        req_dir = self.work_dir / f"{ctx.shot_id}_{lang}_{req_key}"
        req_dir.mkdir(parents=True, exist_ok=True)

        engine = self.synth_ja if lang == "ja" else self.synth_vi
        engine_accepts_profile = "voice_profile" in inspect.signature(engine).parameters
        wavs_with_pauses: list[tuple[Path, int]] = []
        kana_guarded_any = False
        asr_passed_all = True
        total_retries = 0
        max_err = 0.0

        for idx, seg in enumerate(segments):
            work_seg = seg.model_copy(deep=True)
            work_seg.rate = round(max(0.80, min(1.10, work_seg.rate * rate_mult)), 2)

            if lang == "ja" and self.analyzer is not None:
                is_target_kw = bool(ctx.word and idx == 0)
                guarded_text, reading_kana, replaced = guard_ja_segment(
                    work_seg.text,
                    self.analyzer,
                    expected_word=ctx.word if is_target_kw else None,
                    expected_reading=ctx.reading if is_target_kw else None,
                )
                work_seg.synth_text = guarded_text
                if reading_kana:
                    work_seg.reading_kana = reading_kana
                kana_guarded_any = kana_guarded_any or replaced

            attempt_counter = {"n": 0}

            def _synth_once(txt: str, _lg: str, rt: float, _i: int = idx) -> Path:
                attempt_counter["n"] += 1
                out_wav = req_dir / f"seg_{_i:02d}_try_{attempt_counter['n']}.wav"
                if voice_profile and engine_accepts_profile:
                    return engine(txt, rt, out_wav, voice_profile=voice_profile)
                return engine(txt, rt, out_wav)

            best_wav, report = synthesize_with_asr_gate(
                _synth_once,
                self.transcriber,
                work_seg,
                analyzer=self.analyzer if lang == "ja" else None,
                kanji_overrides=({ctx.word: ctx.reading} if (lang == "ja" and ctx.word and ctx.reading) else None),
                max_retries=self.max_asr_retries,
            )
            asr_passed_all = asr_passed_all and bool(report["passed"])
            total_retries += max(0, int(report["attempts"]) - 1)
            max_err = max(max_err, float(report["error_rate"]))
            wavs_with_pauses.append((best_wav, work_seg.pause_after_ms))

        final_wav = req_dir / f"final_{lang}.wav"
        stitch_wavs(wavs_with_pauses, final_wav)
        lufs, tp = measure_lufs(final_wav)
        return final_wav, {
            "kana_guarded": kana_guarded_any,
            "asr_passed": asr_passed_all,
            "asr_retries": total_retries,
            "asr_max_err": round(max_err, 4),
            "lufs": round(lufs, 2),
            "true_peak_db": round(tp, 2),
            "segment_count": len(segments),
        }


def _resolve_model_dir(root: Path, fallback: str) -> str:
    if root.exists():
        if (root / "config.json").exists():
            return str(root)
        ckpts = sorted([d for d in root.glob("checkpoint-*") if d.is_dir()])
        if ckpts:
            return str(ckpts[-1])
    return fallback


class ColabModelRuntime:
    """Lazy loader for GPU inference models on Google Colab L4."""

    def __init__(self, checkpoint_root: Path) -> None:
        self.checkpoint_root = checkpoint_root
        self._loaded = False
        self.llm = None
        self.tok = None
        self.vieneu = None
        self.vieneu_voice = None
        self.qwen_tts = None
        self.teacher_ref_wav: Path | None = None
        self.default_vi_voice_profile = os.environ.get("MOTAGE_VI_VOICE_PROFILE", DEFAULT_VI_VOICE_PROFILE).strip() or DEFAULT_VI_VOICE_PROFILE
        self.vi_voice_prompts: dict[str, Any] = {}
        self.asr_ja = None
        self.asr_vi = None

    def load(self) -> ShotSynthesizerService:
        import importlib.util
        import soundfile as sf  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]
        from peft import PeftModel  # type: ignore[import-not-found]
        from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            pipeline,
        )
        from vieneu import Vieneu  # type: ignore[import-not-found]
        from colab_lmm.scripts.build_script_data import SYSTEM_PROMPT

        meta = json.loads((self.checkpoint_root / "teacher_meta.json").read_text(encoding="utf-8"))
        self.teacher_ref_wav = Path(meta["teacher_ref_wav"])
        vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
        low_vram = vram_gb < 20.0
        compute_dtype = torch.float16 if (low_vram or not torch.cuda.is_bf16_supported()) else torch.bfloat16

        def _flush_mem() -> None:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 1. Layer 1 Qwen3-4B (4-bit) + optional QLoRA adapter
        bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype)
        base_llm = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-4B",
            quantization_config=bnb_cfg,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        adapter_dir = self.checkpoint_root / "qwen3_4b_script_lora"
        self.llm = PeftModel.from_pretrained(base_llm, str(adapter_dir)) if adapter_dir.exists() else base_llm
        self.tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
        _flush_mem()

        # 2. Layer 2a Vietnamese specialist VieNeu-TTS v3 Turbo + merged LoRA speaker
        merged_dir = self.checkpoint_root / "vieneu_teacher_merged"
        if merged_dir.exists():
            self.vieneu = Vieneu(mode="v3turbo", backbone_repo=str(merged_dir))
            vi_voice_id = meta.get("vi_voice_name", "noryokudo_teacher")
        else:
            self.vieneu = Vieneu(mode="v3turbo")
            vi_voice_id = meta.get("preset", "Ngọc Huyền")
        self.vieneu_voice = self.vieneu.get_preset_voice(vi_voice_id)
        _flush_mem()

        # 3. Layer 2b Japanese specialist Qwen3-TTS-1.7B SFT checkpoint
        attn_impl = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa"
        ja_ckpt = self.checkpoint_root / "qwen3_tts_ja_sft"
        ja_model_path = _resolve_model_dir(ja_ckpt, "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        self.qwen_tts = Qwen3TTSModel.from_pretrained(
            ja_model_path,
            device_map="cuda:0",
            dtype=compute_dtype,
            attn_implementation=attn_impl,
        )
        self.ja_speaker = meta.get("ja_speaker_name", "noryokudo_teacher")
        for profile in ("cute_female_2_blend", "warm_male_1_blend", self.default_vi_voice_profile):
            ref_wav = resolve_voice_profile(profile, self.checkpoint_root)
            if ref_wav is not None and profile not in self.vi_voice_prompts and hasattr(self.qwen_tts, "create_voice_clone_prompt"):
                self.vi_voice_prompts[profile] = self.qwen_tts.create_voice_clone_prompt(
                    ref_audio=str(ref_wav),
                    x_vector_only_mode=True,
                )
        _flush_mem()

        # 4. Layer 3 ASR Gates
        self.asr_ja = pipeline(
            "automatic-speech-recognition",
            model="kotoba-tech/kotoba-whisper-v2.0",
            torch_dtype=torch.float16,
            device="cuda:0",
        )
        _flush_mem()
        self.asr_vi = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-large-v3-turbo",
            torch_dtype=torch.float16,
            device="cuda:0",
        )
        _flush_mem()

        _dangling_vi_suffixes = (" là.", " ví.", " ví dụ.", " của.", " và.", " với.", " ở.", " trong.", " cho.")

        def _rewrite(ctx: ShotContext) -> SpokenScript:
            budget = compute_vo_budget(ctx.target_duration_sec, 2)
            payload = {**ctx.model_dump(mode="json"), "vo_budget_sec": budget}
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ]
            prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = self.tok([prompt], return_tensors="pt").to(self.llm.device)
            with torch.inference_mode():
                gen = self.llm.generate(**inputs, max_new_tokens=320, do_sample=False)
            out_txt = self.tok.decode(gen[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            try:
                start = out_txt.find("{")
                end = out_txt.rfind("}")
                script = SpokenScript.model_validate_json(out_txt[start : end + 1])
                if ctx.voiceover.get("ja") and not script.ja_segments:
                    raise ValueError("Missing ja_segments")
                if ctx.voiceover.get("vi") and not script.vi_segments:
                    raise ValueError("Missing vi_segments")
                for seg in script.vi_segments:
                    t = seg.text.strip()
                    if not t or t.lower().endswith(_dangling_vi_suffixes) or t.count("(") != t.count(")"):
                        raise ValueError(f"Truncated VI clause: {t!r}")
                return script
            except Exception:
                return fallback_rule_script(ctx)

        def _synth_vi(text: str, _rate: float, out_wav: Path, voice_profile: str | None = None) -> Path:
            profile = (voice_profile or self.default_vi_voice_profile).strip()
            prompt = self.vi_voice_prompts.get(profile)
            if prompt is None:
                ref_wav = resolve_voice_profile(profile, self.checkpoint_root)
                if ref_wav is not None and hasattr(self.qwen_tts, "create_voice_clone_prompt"):
                    prompt = self.qwen_tts.create_voice_clone_prompt(
                        ref_audio=str(ref_wav),
                        x_vector_only_mode=True,
                    )
                    self.vi_voice_prompts[profile] = prompt
            if prompt is not None and self.qwen_tts is not None:
                wavs, sr = self.qwen_tts.generate_voice_clone(
                    text=text,
                    language="auto",
                    voice_clone_prompt=prompt,
                )
                sf.write(str(out_wav), wavs[0], sr)
                return out_wav
            audio = self.vieneu.infer(text=text, voice=self.vieneu_voice, denoise=True)
            self.vieneu.save(audio, str(out_wav))
            return out_wav

        def _synth_ja(text: str, _rate: float, out_wav: Path) -> Path:
            if (self.checkpoint_root / "qwen3_tts_ja_sft").exists() and hasattr(self.qwen_tts, "generate_custom_voice"):
                wavs, sr = self.qwen_tts.generate_custom_voice(
                    text=text,
                    language="Japanese",
                    speaker=self.ja_speaker,
                )
            else:
                wavs, sr = self.qwen_tts.generate_voice_clone(
                    text=text,
                    language="Japanese",
                    ref_audio=str(self.teacher_ref_wav),
                    x_vector_only_mode=True,
                )
            sf.write(str(out_wav), wavs[0], sr)
            return out_wav

        def _transcribe(wav: Path, lang: str) -> str:
            pipe = self.asr_ja if lang == "ja" else self.asr_vi
            kw = {"generate_kwargs": {"language": "vi"}} if lang == "vi" else {}
            res = pipe(str(wav), **kw)
            return str(res.get("text", "")).strip()

        return ShotSynthesizerService(
            work_dir=self.checkpoint_root / "server_cache",
            rewriter=_rewrite,
            analyzer=FugashiAnalyzer(),
            synth_ja=_synth_ja,
            synth_vi=_synth_vi,
            transcriber=_transcribe,
        )


def create_fastapi_app(service: ShotSynthesizerService):
    """Build FastAPI app exposing /health and /v1/synth_shot."""
    from fastapi import FastAPI, HTTPException  # type: ignore[import-not-found]
    from fastapi.responses import Response  # type: ignore[import-not-found]
    from pydantic import BaseModel

    app = FastAPI(title="motage-bilingual-lmm-tts")

    class SynthRequest(BaseModel):
        text: str
        lang: str
        rate: str = "+0%"
        context: ShotContext | None = None
        voice_profile: str | None = None

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "service": "motage-bilingual-lmm-tts"}

    @app.post("/v1/synth_shot")
    def synth_shot(req: SynthRequest) -> Response:
        try:
            wav_path, meta = service.synth_track(
                text=req.text,
                lang=req.lang,
                context=req.context,
                rate=req.rate,
                voice_profile=req.voice_profile,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        headers = {
            "X-ASR-PASSED": str(meta["asr_passed"]),
            "X-ASR-ERR": str(meta["asr_max_err"]),
            "X-LUFS": str(meta["lufs"]),
            "X-Kana-Guarded": str(meta["kana_guarded"]),
            "X-Retries": str(meta["asr_retries"]),
        }
        return Response(content=wav_path.read_bytes(), media_type="audio/wav", headers=headers)

    return app


def synthesize_batch_manifest(
    service: ShotSynthesizerService,
    manifest_path: Path,
    out_dir: Path,
) -> Path:
    """Synthesize a JSON list of cache-keyed TTS requests cleanly without HTTP transport."""
    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for item in items:
        ctx = ShotContext.model_validate(item["context"]) if item.get("context") is not None else None
        wav_path, meta = service.synth_track(
            text=item["text"],
            lang=item["lang"],
            context=ctx,
            rate=item.get("rate", "+0%"),
            voice_profile=item.get("voice_profile"),
        )
        filename = str(item["filename"])
        dst = out_dir / filename
        shutil.copy2(wav_path, dst)
        results.append({"filename": filename, "lang": item["lang"], **meta})
    report_path = out_dir / "batch_report.json"
    report_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve bilingual VI+JA LMM+TTS on Colab GPU")
    parser.add_argument("--checkpoints", type=Path, default=Path(os.environ.get("MOTAGE_CKPT_DIR", "/content/motage_ckpt")))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--batch-manifest", type=Path, default=None, help="Synthesize JSON batch manifest and exit")
    parser.add_argument("--batch-out", type=Path, default=None, help="Output directory for batch WAVs")
    args = parser.parse_args(argv)
    service = ColabModelRuntime(args.checkpoints).load()
    if args.batch_manifest is not None:
        out_dir = args.batch_out or (args.checkpoints / "batch_out")
        report_path = synthesize_batch_manifest(service, args.batch_manifest, out_dir)
        print(f"OK: synthesized batch -> {report_path}")
        return 0
    import uvicorn  # type: ignore[import-not-found]
    app = create_fastapi_app(service)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
