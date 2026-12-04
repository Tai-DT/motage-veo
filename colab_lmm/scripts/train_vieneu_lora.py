"""Train VieNeu-TTS (Apache 2.0) LoRA + 192-dim speaker embedding on curated studio speaker."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

from colab_lmm.eval.license_audit import audit_manifest


def _discover_finetune_entry(repo_dir: Path) -> Path:
    ft = repo_dir / "finetune"
    for name in ("finetune_lora.py", "train_lora.py", "finetune.py", "train.py"):
        cand = ft / name
        if cand.exists():
            return cand
    py_files = sorted(ft.glob("*.py")) if ft.exists() else []
    if not py_files:
        raise FileNotFoundError(f"No python training script found inside {ft}")
    return py_files[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune VieNeu-TTS LoRA on single curated speaker")
    parser.add_argument("--model-id", default="pnnbao-ump/VieNeu-TTS")
    parser.add_argument("--repo-dir", type=Path, default=Path("/content/VieNeu-TTS"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path(os.environ.get("MOTAGE_CKPT_DIR", "/content/motage_ckpt")))
    args = parser.parse_args(argv)

    ok, violations = audit_manifest([args.model_id])
    if not ok:
        raise RuntimeError(f"License violation: {violations}")

    if not args.repo_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/pnnbao97/VieNeu-TTS.git", str(args.repo_dir)], check=True)

    ds_dst = args.repo_dir / "finetune" / "dataset"
    raw_dst = ds_dst / "raw_audio"
    raw_dst.mkdir(parents=True, exist_ok=True)
    src_dir = args.ckpt_dir / "vi_speaker"
    shutil.copy2(src_dir / "metadata.csv", ds_dst / "metadata.csv")
    for wav in (src_dir / "raw_audio").glob("*.wav"):
        shutil.copy2(wav, raw_dst / wav.name)

    out_lora = args.ckpt_dir / "vieneu_teacher_lora"
    out_lora.mkdir(parents=True, exist_ok=True)

    entry = _discover_finetune_entry(args.repo_dir)
    help_out = subprocess.run(["python", str(entry), "--help"], cwd=str(args.repo_dir / "finetune"), capture_output=True, text=True)
    print(f"[train_vieneu] Inspecting {entry.name}:\n{help_out.stdout[:800]}", flush=True)

    # Pass standard args only if accepted by discovered script
    cmd = ["python", str(entry)]
    htext = help_out.stdout + help_out.stderr
    if "--output_dir" in htext:
        cmd += ["--output_dir", str(out_lora)]
    elif "--output" in htext:
        cmd += ["--output", str(out_lora)]
    if "--epochs" in htext:
        cmd += ["--epochs", "8"]
    elif "--num_train_epochs" in htext:
        cmd += ["--num_train_epochs", "8"]

    subprocess.run(cmd, cwd=str(args.repo_dir / "finetune"), check=True)
    print(f"OK: VieNeu-TTS LoRA training finished -> {out_lora}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
