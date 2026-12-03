import subprocess
from pathlib import Path

import pytest

from motage import project as proj
from motage.schema import Character, Project, Shot, Take


def make_clip(path: Path, seconds: float = 3, size: str = "1280x720", audio: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=24:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)
    return path


def make_tone(path: Path, seconds: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"sine=frequency=880:duration={seconds}", "-c:a", "libmp3lame", str(path)], check=True)
    return path


@pytest.fixture
def tmp_project(tmp_path):
    def _make(**kw) -> Project:
        p = Project(id="t1", template="social_short", title="Test", **kw)
        proj.bind(p, tmp_path / "t1")
        proj.save(p)
        return p
    return _make


@pytest.fixture
def fake_synth():
    def synth(text, lang, out_dir, seconds=5.0):
        out = out_dir / f"tone_{lang}_{abs(hash(text)) % 10_000}.mp3"
        if not out.exists():
            make_tone(out, seconds)
        from motage.ffutil import duration
        return out, duration(out)
    return synth


__all__ = ["make_clip", "make_tone", "Character", "Shot", "Take"]
