"""Verify Colab L4 GPU environment and install runtime/training dependencies."""
from __future__ import annotations

import shutil
import subprocess
import sys


def main() -> int:
    import torch  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available on Colab runtime", file=sys.stderr)
        return 2
    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    disk_free_gb = shutil.disk_usage("/content").free / 1e9
    print(f"GPU: {name} ({vram_gb:.1f} GB VRAM), free disk /content: {disk_free_gb:.1f} GB")

    if not shutil.which("espeak-ng"):
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "espeak-ng", "ffmpeg"], check=True)

    pkgs = [
        "transformers>=4.51.0",
        "accelerate>=1.2.0",
        "peft>=0.14.0",
        "bitsandbytes>=0.45.0",
        "datasets>=3.0.0",
        "qwen-tts",
        "vieneu",
        "fugashi[unidic-lite]",
        "soundfile",
        "speechbrain",
        "fastapi",
        "uvicorn",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)
    print("OK: Colab dependencies installed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
