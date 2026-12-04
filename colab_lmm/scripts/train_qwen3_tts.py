"""Run Qwen3-TTS-12Hz-1.7B-Base (Apache 2.0) SFT on curated single-speaker Japanese corpus (--lr 2e-6)."""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
from pathlib import Path

from colab_lmm.eval.license_audit import audit_manifest


def _patch_sft_script(ft_dir: Path, low_vram_t4: bool) -> Path:
    src = ft_dir / "sft_12hz.py"
    txt = src.read_text(encoding="utf-8")
    if importlib.util.find_spec("flash_attn") is None:
        txt = txt.replace('attn_implementation="flash_attention_2"', 'attn_implementation="sdpa"')

    # Unconditionally skip copying root 3.8GB model.safetensors (preserve speech_tokenizer/*.safetensors!)
    txt = txt.replace(
        "shutil.copytree(MODEL_PATH, output_dir, dirs_exist_ok=True)",
        'shutil.copytree(MODEL_PATH, output_dir, dirs_exist_ok=True, ignore=lambda d, _f: ["model.safetensors"] if os.path.abspath(d) == os.path.abspath(MODEL_PATH) else [])',
    )
    if low_vram_t4:
        txt = re.sub(
            r"Accelerator\([^)]*\)",
            'Accelerator(gradient_accumulation_steps=8, mixed_precision="no")',
            txt,
            count=1,
        )
        txt = txt.replace("torch_dtype=torch.bfloat16,", "torch_dtype=torch.float16,")
        txt = txt.replace("from torch.optim import AdamW", "from bitsandbytes.optim import AdamW8bit as AdamW")
        old_opt = "optimizer = AdamW(qwen3tts.model.parameters(), lr=args.lr, weight_decay=0.01)"
        new_opt = (
            "qwen3tts.model.speaker_encoder.requires_grad_(False)\n"
            '    layers = getattr(getattr(qwen3tts.model.talker, "model", None), "layers", None)\n'
            "    if layers is not None and len(layers) > 12:\n"
            "        for lyr in layers[:len(layers)//2]:\n"
            "            lyr.requires_grad_(False)\n"
            "    trainable = [p for p in qwen3tts.model.parameters() if p.requires_grad]\n"
            '    print(f"[T4 low-VRAM] trainable params: {sum(p.numel() for p in trainable):,}", flush=True)\n'
            "    optimizer = AdamW(trainable, lr=args.lr, weight_decay=0.01)"
        )
        txt = txt.replace(old_opt, new_opt)
        # On 12.7 GB CPU-RAM T4 VMs, saving 3.6 GB safetensors every epoch causes severe thrashing.
        txt = txt.replace(
            "        if accelerator.is_main_process:",
            "        if accelerator.is_main_process and epoch == num_epochs - 1:",
        )
        txt = txt.replace(
            '            state_dict = {k: v.detach().to("cpu") for k, v in unwrapped_model.state_dict().items()}',
            (
                "            import gc\n"
                "            optimizer.zero_grad(set_to_none=True)\n"
                "            del optimizer\n"
                "            gc.collect()\n"
                "            if torch.cuda.is_available():\n"
                "                torch.cuda.empty_cache()\n"
                '            state_dict = {k: v.detach().to("cpu") for k, v in unwrapped_model.state_dict().items() if not k.startswith("speaker_encoder")}\n'
                "            del qwen3tts, model, unwrapped_model\n"
                "            gc.collect()\n"
                "            if torch.cuda.is_available():\n"
                "                torch.cuda.empty_cache()"
            ),
        )
    else:
        txt = re.sub(
            r"Accelerator\([^)]*\)",
            'Accelerator(gradient_accumulation_steps=4, mixed_precision="bf16")',
            txt,
            count=1,
        )

    patched = ft_dir / "sft_12hz_patched.py"
    patched.write_text(txt, encoding="utf-8")
    return patched


def main(argv: list[str] | None = None) -> int:
    import torch  # type: ignore[import-not-found]
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    parser = argparse.ArgumentParser(description="Train Qwen3-TTS-1.7B Japanese teacher speaker (--lr 2e-6)")
    parser.add_argument("--init-model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--tokenizer-model", default="Qwen/Qwen3-TTS-Tokenizer-12Hz")
    parser.add_argument("--repo-dir", type=Path, default=Path("/content/Qwen3-TTS"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path(os.environ.get("MOTAGE_CKPT_DIR", "/content/motage_ckpt")))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=str, default="2e-6")
    args = parser.parse_args(argv)

    ok, violations = audit_manifest([args.init_model, args.tokenizer_model])
    if not ok:
        raise RuntimeError(f"License violation: {violations}")

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    low_vram_t4 = vram_gb < 20.0
    batch_size = 1 if low_vram_t4 else args.batch_size

    if not args.repo_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/QwenLM/Qwen3-TTS.git", str(args.repo_dir)], check=True)

    # Upstream sft_12hz.py expects --init_model_path to be a local folder for shutil.copytree()
    local_base_dir = snapshot_download(repo_id=args.init_model)

    ft_dir = args.repo_dir / "finetuning"
    raw_jsonl = args.ckpt_dir / "ja_sft" / "train_raw.jsonl"
    codes_jsonl = args.ckpt_dir / "ja_sft" / "train_with_codes.jsonl"
    out_model = args.ckpt_dir / "qwen3_tts_ja_sft"
    out_model.mkdir(parents=True, exist_ok=True)

    if not codes_jsonl.exists():
        subprocess.run(
            [
                "python",
                str(ft_dir / "prepare_data.py"),
                "--device",
                "cuda:0",
                "--tokenizer_model_path",
                args.tokenizer_model,
                "--input_jsonl",
                str(raw_jsonl),
                "--output_jsonl",
                str(codes_jsonl),
            ],
            cwd=str(ft_dir),
            check=True,
        )

    sft_entry = _patch_sft_script(ft_dir, low_vram_t4=low_vram_t4)
    subprocess.run(
        [
            "python3",
            "-u",
            str(sft_entry),
            "--init_model_path",
            local_base_dir,
            "--output_model_path",
            str(out_model),
            "--train_jsonl",
            str(codes_jsonl),
            "--batch_size",
            str(batch_size),
            "--lr",
            args.lr,
            "--num_epochs",
            str(args.epochs),
            "--speaker_name",
            "noryokudo_teacher",
        ],
        cwd=str(ft_dir),
        check=True,
    )
    print(f"OK: trained Qwen3-TTS Japanese speaker (low_vram_t4={low_vram_t4}) -> {out_model}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
