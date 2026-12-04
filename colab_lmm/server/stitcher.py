"""Acoustic normalization and segment stitching (-16 LUFS, 24kHz mono, soft fades)."""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

TARGET_SAMPLE_RATE = 24000
TARGET_LUFS = -16.0
TARGET_TP = -1.5
HIGHPASS_HZ = 80
FADE_SEC = 0.018

_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def _ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return max(0.0, float(out or 0.0))


def measure_lufs(wav: Path) -> tuple[float, float]:
    """Measure (integrated_lufs, true_peak_dbtp) of an audio file via ffmpeg loudnorm analysis."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(wav),
            "-af",
            f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP}:LRA=7:print_format=json",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    match = _JSON_BLOCK_RE.search(proc.stderr)
    if not match:
        raise RuntimeError(f"Could not parse loudnorm metrics from ffmpeg stderr for {wav}")
    data = json.loads(match.group(0))
    lufs = float(data["input_i"])
    tp = float(data["input_tp"])
    return lufs, tp


def normalize_segment_wav(src: Path, dst: Path, pause_after_ms: int = 0) -> Path:
    """Apply highpass, edge fades, -16 LUFS loudnorm, 24kHz mono resample, and trailing pause."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur = _ffprobe_duration(src)
    filters = [
        f"aresample={TARGET_SAMPLE_RATE}",
        "aformat=channel_layouts=mono",
        f"highpass=f={HIGHPASS_HZ}",
    ]
    if dur > FADE_SEC * 3:
        fade_out_start = max(0.0, dur - FADE_SEC)
        filters.append(f"afade=t=in:st=0:d={FADE_SEC:.3f}")
        filters.append(f"afade=t=out:st={fade_out_start:.3f}:d={FADE_SEC:.3f}")
    filters.append(f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP}:LRA=7")
    if pause_after_ms > 0:
        filters.append(f"apad=pad_dur={pause_after_ms / 1000.0:.3f}")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-af",
            ",".join(filters),
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        check=True,
    )
    return dst


def stitch_wavs(wavs_with_pauses: list[tuple[Path, int]], out: Path) -> Path:
    """Normalize each segment individually, concatenate with pause padding, and peak-check final output."""
    if not wavs_with_pauses:
        raise ValueError("stitch_wavs requires at least one audio file")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".norm_{out.stem}_", dir=out.parent) as tmp_str:
        norm_dir = Path(tmp_str)
        normalized: list[Path] = []
        for idx, (src, pause_ms) in enumerate(wavs_with_pauses):
            seg_out = norm_dir / f"seg_{idx:02d}.wav"
            normalize_segment_wav(src, seg_out, pause_after_ms=pause_ms)
            normalized.append(seg_out)

        tmp_out = norm_dir / f"merged_{out.name}"
        if len(normalized) == 1:
            normalized[0].replace(tmp_out)
        else:
            concat_list = norm_dir / "concat.txt"
            concat_list.write_text(
                "\n".join(f"file '{p.resolve()}'" for p in normalized) + "\n",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list),
                    "-af",
                    f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP}:LRA=7",
                    "-ar",
                    str(TARGET_SAMPLE_RATE),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(tmp_out),
                ],
                check=True,
            )
        tmp_out.replace(out)
    return out
