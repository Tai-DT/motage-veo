"""Train VieNeu-TTS v3 Turbo (Apache 2.0) LoRA + pack speaker embedding voice."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

from colab_lmm.eval.license_audit import audit_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune VieNeu-TTS v3 Turbo LoRA on single curated speaker")
    parser.add_argument("--model-id", default="pnnbao-ump/VieNeu-TTS-v3-Turbo")
    parser.add_argument("--repo-dir", type=Path, default=Path("/content/VieNeu-TTS"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path(os.environ.get("MOTAGE_CKPT_DIR", "/content/motage_ckpt")))
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args(argv)

    ok, violations = audit_manifest(["pnnbao-ump/VieNeu-TTS", args.model_id])
    if not ok:
        raise RuntimeError(f"License violation: {violations}")

    if not args.repo_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/pnnbao97/VieNeu-TTS.git", str(args.repo_dir)], check=True)

    ft_dir = args.repo_dir / "finetune"
    ds_dst = ft_dir / "dataset"
    raw_dst = ds_dst / "raw_audio"
    parquet_path = ds_dst / "train.parquet"
    if not parquet_path.exists():
        if ds_dst.exists():
            shutil.rmtree(ds_dst)
        raw_dst.mkdir(parents=True, exist_ok=True)
        src_dir = args.ckpt_dir / "vi_speaker"
        shutil.copy2(src_dir / "metadata.csv", ds_dst / "metadata.csv")
        for wav in (src_dir / "raw_audio").glob("*.wav"):
            shutil.copy2(wav, raw_dst / wav.name)

    local_ref_wav = ds_dst / "teacher_ref.wav"
    shutil.copy2(args.ckpt_dir / "teacher_ref.wav", local_ref_wav)

    runs_dir = ft_dir / "output"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Encode audio + phonemize + extract 192-d speaker embeddings (reuse if already curated for this dataset)
    if not parquet_path.exists():
        subprocess.run(
            ["python", str(ft_dir / "prepare_dataset.py"), "--dataset-dir", str(ds_dst)],
            cwd=str(args.repo_dir),
            check=True,
        )

    # 2. Train LoRA on backbone + merge full v3-Turbo model
    import torch  # type: ignore[import-not-found]
    train_cmd = [
        "python",
        str(ft_dir / "train_lora.py"),
        "--data",
        str(parquet_path),
        "--run",
        "noryokudo_teacher",
        "--output-dir",
        str(runs_dir),
        "--base",
        args.model_id,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        "4",
        "--grad-accum",
        "4",
        "--eval-every",
        "25",
        "--save-every",
        "100",
        "--merge",
    ]
    if not torch.cuda.is_bf16_supported() or torch.cuda.get_device_properties(0).total_memory / 1e9 < 20.0:
        train_cmd.append("--no-bf16")
    subprocess.run(train_cmd, cwd=str(args.repo_dir), check=True)

    merged_dir = runs_dir / "noryokudo_teacher" / "merged"
    # 3. Embed speaker preset inside voices_v3_turbo.json for inference
    subprocess.run(
        [
            "python",
            str(ft_dir / "make_voice.py"),
            "--audio",
            str(local_ref_wav),
            "--name",
            "noryokudo_teacher",
            "--description",
            "Nữ · Bắc · Giáo viên JLPT tự nhiên",
            "--gender",
            "female",
            "--out",
            str(merged_dir),
            "--base",
            args.model_id,
        ],
        cwd=str(args.repo_dir),
        check=True,
    )

    final_dst = args.ckpt_dir / "vieneu_teacher_merged"
    if final_dst.exists() or final_dst.is_symlink():
        shutil.rmtree(final_dst, ignore_errors=True)
        final_dst.unlink(missing_ok=True)
    shutil.copytree(merged_dir, final_dst)

    # Lightweight portable backup (~13 MB adapter + voices_v3_turbo.json) for fast local sync
    light_dst = args.ckpt_dir / "vieneu_light"
    if light_dst.exists():
        shutil.rmtree(light_dst, ignore_errors=True)
    shutil.copytree(runs_dir / "noryokudo_teacher" / "adapter", light_dst / "adapter")
    shutil.copy2(merged_dir / "voices_v3_turbo.json", light_dst / "voices_v3_turbo.json")
    print(f"OK: VieNeu-TTS v3 Turbo LoRA merged & voice packed -> {final_dst}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
