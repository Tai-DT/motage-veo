"""Aspect-ratio canvases and fit filters (crop vs blur-pad)."""
from __future__ import annotations

SIZES: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
}


def ratio_size(ratio: str) -> tuple[int, int]:
    try:
        return SIZES[ratio]
    except KeyError:
        raise ValueError(f"unsupported ratio {ratio!r}; use one of {list(SIZES)}") from None


def ratio_slug(ratio: str) -> str:
    return ratio.replace(":", "x")


def strategy(sw: int, sh: int, tw: int, th: int) -> str:
    """'scale' | 'crop' | 'pad'. Crop only when it keeps most of the picture."""
    src, tgt = sw / sh, tw / th
    if abs(src - tgt) < 0.01:
        return "scale"
    if src > tgt:  # source wider: crop sides
        return "crop" if tgt / src >= 0.5 else "pad"
    return "crop" if src / tgt >= 0.8 else "pad"  # source taller: crop top/bottom


def fit_filter(inp: str, out: str, sw: int, sh: int, tw: int, th: int, tag: str = "f") -> str:
    """Filtergraph fragment mapping [inp] (sw x sh) onto a tw x th canvas as [out]."""
    mode = strategy(sw, sh, tw, th)
    if mode == "scale":
        return f"[{inp}]scale={tw}:{th},setsar=1[{out}]"
    if mode == "crop":
        return (f"[{inp}]scale={tw}:{th}:force_original_aspect_ratio=increase,"
                f"crop={tw}:{th},setsar=1[{out}]")
    return (
        f"[{inp}]split=2[{tag}a][{tag}b];"
        f"[{tag}a]scale={tw}:{th}:force_original_aspect_ratio=increase,crop={tw}:{th},"
        f"gblur=sigma=40,eq=brightness=-0.08[{tag}bg];"
        f"[{tag}b]scale={tw}:{th}:force_original_aspect_ratio=decrease[{tag}fg];"
        f"[{tag}bg][{tag}fg]overlay=(W-w)/2:(H-h)/2,setsar=1[{out}]"
    )
