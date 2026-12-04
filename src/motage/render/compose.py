"""Post-production: segments -> crossfaded master -> per-ratio exports (spec §5.6)."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .. import ffutil
from ..project import ASSETS, log
from ..schema import Project, Shot
from . import reframe, subtitles, tts
from .spoken import ShotContext

FPS = 30
XF = 0.25  # crossfade seconds
GAP = 0.35  # silence between voiceover lines
LEAD = 0.4  # voiceover starts this long into a shot
TAIL = 0.5
NATIVE_DB = -18
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
       "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]

SynthFn = Callable[[str, str, Path], tuple[Path, float]]


@dataclass
class Line:
    lang: str
    text: str
    audio: Path
    dur: float


@dataclass
class Segment:
    path: Path
    dur: float
    cues: list[subtitles.Cue] = field(default_factory=list)  # relative to segment start


def _music_file(p: Project) -> Path | None:
    root = ASSETS / "music"
    pool = []
    if p.music and (root / p.music).is_dir():
        pool = sorted((root / p.music).glob("*.mp3")) + sorted((root / p.music).glob("*.m4a"))
    if not pool and root.is_dir():
        pool = sorted(root.rglob("*.mp3")) + sorted(root.rglob("*.m4a"))
    return random.Random(p.id).choice(pool) if pool else None


def build_segment(clip: Path, lines: list[Line], seg_d: float, size: tuple[int, int],
                  out: Path) -> Path:
    tw, th = size
    sw, sh = ffutil.video_size(clip)
    clip_d = ffutil.duration(clip)
    use = min(clip_d, seg_d)
    pad = max(0.0, seg_d - use)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(clip)]
    native = ffutil.has_audio(clip)
    if not native:
        cmd += ["-f", "lavfi", "-t", f"{seg_d:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    first_vo = 1 if native else 2
    for ln in lines:
        cmd += ["-i", str(ln.audio)]
    fg = [
        f"[0:v]trim=0:{use:.3f},setpts=PTS-STARTPTS,fps={FPS}[v0]",
        reframe.fit_filter("v0", "v1", sw, sh, tw, th, tag="s"),
        f"[v1]tpad=stop_mode=clone:stop_duration={pad:.3f},trim=0:{seg_d:.3f},format=yuv420p[v]",
    ]
    base = (f"[0:a]atrim=0:{use:.3f},asetpts=PTS-STARTPTS,aresample=48000,volume={NATIVE_DB}dB,"
            f"apad[a0]") if native else "[1:a]anull[a0]"
    fg.append(base)
    mix = ["[a0]"]
    t = LEAD
    for i, ln in enumerate(lines):
        ms = int(t * 1000)
        fg.append(f"[{first_vo + i}:a]aresample=48000,aformat=channel_layouts=stereo,"
                  f"adelay={ms}|{ms}[vo{i}]")
        mix.append(f"[vo{i}]")
        t += ln.dur + GAP
    fg.append(f"{''.join(mix)}amix=inputs={len(mix)}:normalize=0:duration=longest,"
              f"atrim=0:{seg_d:.3f}[a]")
    cmd += ["-filter_complex", ";".join(fg), "-map", "[v]", "-map", "[a]",
            "-t", f"{seg_d:.3f}", *ENC, str(out)]
    ffutil.run(cmd)
    return out


def shot_segment(p: Project, s: Shot, idx: int, size: tuple[int, int], synth: SynthFn) -> Segment:
    if s.selected is None or not s.takes[s.selected].file:
        raise ValueError(f"{s.id}: no selected take")
    clip = p.dir / s.takes[s.selected].file
    tmp = p.dir / "tmp"
    lines: list[Line] = []
    ov = s.overlay
    ctx = ShotContext(
        shot_id=s.id,
        target_duration_sec=s.duration or 8.0,
        word=ov.word if ov else None,
        reading=ov.reading if ov else None,
        meaning=ov.meaning if ov else None,
        voiceover=s.voiceover,
    )
    for lang in p.language.voice:
        text = s.voiceover.get(lang)
        if text:
            if synth is tts.synth:
                audio, d = tts.synth(text, lang, tmp / "tts", context=ctx)
            else:
                audio, d = synth(text, lang, tmp / "tts")
            lines.append(Line(lang, text, audio, d))
    vo_total = sum(ln.dur for ln in lines) + GAP * max(0, len(lines) - 1)
    base = min(ffutil.duration(clip), s.duration or 999)
    seg_d = max(base, LEAD + vo_total + TAIL) if lines else base
    path = build_segment(clip, lines, seg_d, size, tmp / f"seg_{idx:02d}_{s.id}.mp4")

    cues: list[subtitles.Cue] = []
    max_chars = 16 if size[0] < size[1] else 26
    t = LEAD
    voiced = set()
    for ln in lines:
        voiced.add(ln.lang)
        if ln.lang in p.language.subtitles:
            text = s.subtitle.get(ln.lang, ln.text)
            limit = max_chars if subtitles.CJK.search(text) else max_chars * 2
            cues += subtitles.chunk(text, t, t + ln.dur, limit)
        t += ln.dur + GAP
    for lang in p.language.subtitles:
        text = s.subtitle.get(lang) or (s.voiceover.get(lang) if lang not in voiced else None)
        if text and lang not in voiced:
            cues.append(subtitles.Cue(start=0.2, end=seg_d - 0.2, text=text))
    ov = s.overlay
    if ov and ov.kind == "word_card":
        cues.append(subtitles.Cue(start=0.0, end=seg_d, kind="word_card", word=ov.word,
                                  reading=ov.reading, meaning=ov.meaning))
    elif ov and ov.text:
        if ov.kind == "cta":
            cues.append(subtitles.Cue(start=max(0.0, seg_d - 3.0), end=seg_d, kind="title", text=ov.text))
        else:
            cues.append(subtitles.Cue(start=0.0, end=seg_d, kind="badge", text=ov.text))
    return Segment(path, ffutil.duration(path), cues)


def concat(segments: list[Segment], out: Path) -> tuple[Path, list[subtitles.Cue]]:
    """Crossfade segments; return master path and cues in absolute time."""
    cues: list[subtitles.Cue] = []
    offset = 0.0
    starts = []
    for seg in segments:
        starts.append(offset)
        for c in seg.cues:
            cues.append(subtitles.Cue(**{**c.__dict__, "start": c.start + offset, "end": c.end + offset}))
        offset += seg.dur - XF
    if len(segments) == 1:
        ffutil.run(["ffmpeg", "-y", "-v", "error", "-i", str(segments[0].path), "-c", "copy", str(out)])
        return out, cues
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for seg in segments:
        cmd += ["-i", str(seg.path)]
    fg, vprev, aprev = [], "0:v", "0:a"
    for i in range(1, len(segments)):
        off = starts[i]
        vo, ao = f"v{i}", f"a{i}"
        fg.append(f"[{vprev}][{i}:v]xfade=transition=fade:duration={XF}:offset={off:.3f}[{vo}]")
        fg.append(f"[{aprev}][{i}:a]acrossfade=d={XF}[{ao}]")
        vprev, aprev = vo, ao
    cmd += ["-filter_complex", ";".join(fg), "-map", f"[{vprev}]", "-map", f"[{aprev}]", *ENC, str(out)]
    ffutil.run(cmd)
    return out, cues


def add_music(master: Path, music: Path | None, out: Path) -> Path:
    if music is None:
        return master
    d = ffutil.duration(master)
    fg = (
        "[0:a]asplit=2[voice][sc];"
        f"[1:a]aresample=48000,aformat=channel_layouts=stereo,volume=0.22,"
        f"afade=t=out:st={max(0, d - 1.5):.3f}:d=1.5[m];"
        "[m][sc]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[md];"
        "[voice][md]amix=inputs=2:normalize=0:duration=first[a]"
    )
    ffutil.run(["ffmpeg", "-y", "-v", "error", "-i", str(master), "-stream_loop", "-1", "-i", str(music),
                "-filter_complex", fg, "-map", "0:v", "-map", "[a]", "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k", "-t", f"{d:.3f}", str(out)])
    return out


def export_ratio(p: Project, master: Path, cues: list[subtitles.Cue], ratio: str) -> Path:
    tw, th = reframe.ratio_size(ratio)
    sw, sh = ffutil.video_size(master)
    work = p.dir / "tmp" / f"cues_{reframe.ratio_slug(ratio)}"
    out = p.dir / "out" / f"{p.id}_{reframe.ratio_slug(ratio)}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(master)]
    fg = [reframe.fit_filter("0:v", "base", sw, sh, tw, th, tag="r")]
    cur, n = "base", 1
    for i, c in enumerate(cues):
        png = subtitles.render_cue(c, (tw, th), p.caption_style, work / f"cue_{i:03d}.png")
        cmd += ["-i", str(png)]
        nxt = f"o{i}"
        fg.append(f"[{cur}][{n}:v]overlay=0:0:enable='between(t,{c.start:.3f},{c.end:.3f})'[{nxt}]")
        cur, n = nxt, n + 1
    logo = ASSETS / "brand" / "logo.png"
    if p.brand and logo.exists():
        lw = int(min(tw, th) * 0.16)
        cmd += ["-i", str(logo)]
        fg.append(f"[{n}:v]scale={lw}:-1,format=rgba,colorchannelmixer=aa=0.85[lg]")
        fg.append(f"[{cur}][lg]overlay=W-w-{int(tw * 0.04)}:{int(th * 0.03)}[lgo]")
        cur = "lgo"
    fg.append(f"[{cur}]format=yuv420p[vout]")
    cmd += ["-filter_complex", ";".join(fg), "-map", "[vout]", "-map", "0:a",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-movflags", "+faststart", str(out)]
    ffutil.run(cmd)
    return out


def render_project(p: Project, ratios: list[str] | None = None, synth: SynthFn | None = None) -> list[Path]:
    synth = synth or tts.synth
    size = reframe.ratio_size(p.aspect)
    shots = [s for s in p.shots if s.state in ("selected", "rendered")]
    if not shots:
        raise ValueError("no selected shots to render")
    tmp = p.dir / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    segments = [shot_segment(p, s, i, size, synth) for i, s in enumerate(shots)]
    outro = ASSETS / "brand" / "outro.mp4"
    if p.brand and outro.exists():
        d = ffutil.duration(outro)
        segments.append(Segment(build_segment(outro, [], d, size, tmp / "seg_99_outro.mp4"), d))
    master, cues = concat(segments, tmp / "master.mp4")
    master = add_music(master, _music_file(p), tmp / "master_music.mp4")
    outs = [export_ratio(p, master, cues, r) for r in (ratios or p.ratios())]
    log(p, "render", outputs=[str(o.relative_to(p.dir)) for o in outs])
    return outs
