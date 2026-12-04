"""Run Qwen3-TTS-12Hz-1.7B-Base (Apache 2.0) SFT on curated single-speaker Japanese corpus (--lr 2e-6)."""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
from pathlib import Path

from colab_lmm.eval.license_audit import audit_manifest


def _patch_sft_script(ft_dir: Path) -> Path:
    src = ft_dir / "sft_12hz.py"
    txt = src.read_text(encoding="utf-8")
    if importlib.util.find_spec("flash_attn") is None:
        txt = txt.replace('attn_implementation="flash_attention_2"', 'attn_implementation="sdpa"')
    if importlib.util.find_spec("tensorboard") is None:
        txt = txt.replace(', log_with="tensorboard"', "")
    patched = ft_dir / "sft_12hz_patched.py"
    patched.write_text(txt, encoding="utf-8")
    return patched


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Qwen3-TTS-1.7B Japanese teacher speaker (--lr 2e-6)")
    parser.add_argument("--init-model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--tokenizer-model", default="Qwen/Qwen3-TTS-Tokenizer-12Hz")
    parser.add_argument("--repo-dir", type=Path, default=Path("/content/Qwen3-TTS"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path(os.environ.get("MOTAGE_CKPT_DIR", "/content/motage_ckpt")))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=str, default="2e-6")
    args = parser.parse_args(argv)

    ok, violations = audit_manifest([args.init_model, args.tokenizer_model])
    if not ok:
        raise RuntimeError(f"License violation: {violations}")

    if not args.repo_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/QwenLM/Qwen3-TTS.git", str(args.repo_dir)], check=True)

    ft_dir = args.repo_dir / "finetuning"
    raw_jsonl = args.ckpt_dir / "ja_sft" / "train_raw.jsonl"
    codes_jsonl = args.ckpt_dir / "ja_sft" / "train_with_codes.jsonl"
    out_model = args.ckpt_dir / "qwen3_tts_ja_sft"
    out_model.mkdir(parents=True, exist_ok=True)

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

    sft_entry = _patch_sft_script(ft_dir)
    subprocess.run(
        [
            "python",
            str(sft_entry),
            "--init_model_path",
            args.init_model,
            "--output_model_path",
            str(out_model),
            "--train_jsonl",
            str(codes_jsonl),
            "--batch_size",
            str(args.batch_size),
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
    print(f"OK: trained Qwen3-TTS Japanese speaker -> {out_model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
