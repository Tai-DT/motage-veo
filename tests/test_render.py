from PIL import Image

from motage import ffutil
from motage.render import compose, reframe, subtitles
from motage.schema import Overlay, Shot, Take

from .conftest import make_clip


def test_strategy():
    assert reframe.strategy(1920, 1080, 1080, 1920) == "pad"   # 16:9 -> 9:16
    assert reframe.strategy(1920, 1080, 1080, 1080) == "crop"  # 16:9 -> 1:1
    assert reframe.strategy(1080, 1920, 1080, 1080) == "pad"   # 9:16 -> 1:1
    assert reframe.strategy(1280, 720, 1920, 1080) == "scale"


def test_parse_ruby():
    assert subtitles.parse_ruby("会議[かいぎ]を始める") == [("会議", "かいぎ"), ("を始める", None)]


def test_cue_png_has_ink(tmp_path):
    out = subtitles.render_cue(subtitles.Cue(0, 1, "会議[かいぎ]を始めます"), (1080, 1920), "vocab",
                               tmp_path / "c.png")
    img = Image.open(out)
    assert img.size == (1080, 1920)
    assert img.getbbox() is not None  # something was drawn
    vi = subtitles.render_cue(subtitles.Cue(0, 1, "Cuộc họp bắt đầu lúc mấy giờ?"), (1080, 1920),
                              "social", tmp_path / "v.png")
    assert Image.open(vi).getbbox() is not None
    bg = subtitles.render_cue(subtitles.Cue(0, 1, "Cà phê phin ☕", kind="badge"), (1080, 1920),
                              "social", tmp_path / "b.png")
    bimg = Image.open(bg)
    assert bimg.getbbox()[1] < 400  # top badge stays away from bottom captions


def test_fonts_cover_japanese_and_vietnamese():
    assert "ヒラギノ" in subtitles.font_path("会議") or "Unicode" in subtitles.font_path("会議")
    assert subtitles.font_path("Cuộc họp").endswith(".ttf")


def test_chunk_times_cover_span():
    cues = subtitles.chunk("Hôm nay chúng ta học năm từ vựng mới về công việc văn phòng", 1.0, 5.0, 20)
    assert len(cues) >= 3
    assert abs(cues[0].start - 1.0) < 1e-6 and abs(cues[-1].end - 5.0) < 1e-6


def _selected_shot(p, sid, clip, **kw):
    return Shot(id=sid, prompt="x", state="selected", selected=0,
                takes=[Take(file=str(clip.relative_to(p.dir)))], **kw)


def test_voiceover_longer_than_clip_extends_shot(tmp_project, fake_synth):
    p = tmp_project(aspect="9:16")
    clip = make_clip(p.dir / "shots/s01/take_1.mp4", seconds=3)
    s = _selected_shot(p, "s01", clip, voiceover={"vi": "xin chào"})
    seg = compose.shot_segment(p, s, 0, (1080, 1920), fake_synth)
    assert seg.dur >= 5.0 + compose.LEAD
    assert ffutil.video_size(seg.path) == (1080, 1920)


def test_render_two_ratios(tmp_project, fake_synth):
    p = tmp_project(aspect="9:16", export_ratios=["16:9"], brand=False,
                    language={"voice": ["vi"], "subtitles": ["vi"], "furigana": False})
    c1 = make_clip(p.dir / "shots/s01/take_1.mp4", seconds=3, audio=True)
    c2 = make_clip(p.dir / "shots/s02/take_1.mp4", seconds=3, size="720x1280", audio=False)
    p.shots = [
        _selected_shot(p, "s01", c1, voiceover={"vi": "Một"},
                       overlay=Overlay(kind="word_card", word="会議", reading="かいぎ", meaning="cuộc họp")),
        _selected_shot(p, "s02", c2, voiceover={"vi": "Hai"}),
    ]
    outs = compose.render_project(p, synth=fake_synth)
    assert [o.name for o in outs] == ["t1_9x16.mp4", "t1_16x9.mp4"]
    assert ffutil.video_size(outs[0]) == (1080, 1920)
    assert ffutil.video_size(outs[1]) == (1920, 1080)
    assert ffutil.has_audio(outs[0])
    assert ffutil.duration(outs[0]) > 10
