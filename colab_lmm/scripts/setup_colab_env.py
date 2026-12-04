"""Verify Colab L4 GPU environment and install pinned runtime/training dependencies."""
from __future__ import annotations

import shutil
import subprocess
import sys


def _stream(cmd: list[str]) -> None:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"Command failed: {cmd}")


def main() -> int:
    import torch  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available on Colab runtime", file=sys.stderr)
        return 2
    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    disk_free_gb = shutil.disk_usage("/content").free / 1e9
    print(f"GPU: {name} ({vram_gb:.1f} GB VRAM), free disk /content: {disk_free_gb:.1f} GB", flush=True)

    if not shutil.which("espeak-ng") or not shutil.which("sox"):
        _stream(["bash", "-lc", "DEBIAN_FRONTEND=noninteractive apt-get update && apt-get install -y --no-install-recommends espeak-ng ffmpeg sox"])

    pkgs = [
        "bitsandbytes",
        "qwen-tts",
        "vieneu",
        "fugashi[unidic-lite]",
        "soundfile",
        "speechbrain",
    ]
    _stream([sys.executable, "-m", "pip", "install", "--no-input", *pkgs])
    print("OK: Colab dependencies installed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
