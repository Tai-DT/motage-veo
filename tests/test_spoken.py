"""Tests for SpokenScript schema, Vietnamese spoken normalization, and duration budgeting."""
from motage.render.spoken import (
    ShotContext,
    SpokenScript,
    SpokenSegment,
    compact_script_to_budget,
    compute_vo_budget,
    fallback_rule_script,
    normalize_vi_for_speech,
)


def test_vo_budget_matches_compose_constants():
    # compose.py uses LEAD=0.4, TAIL=0.5, GAP=0.35 -> 8.0 - 1.25 = 6.75
    assert compute_vo_budget(8.0, num_tracks=2) == 6.75
    assert compute_vo_budget(8.0, num_tracks=1) == 7.1


def test_normalize_vi_for_speech_handles_n5_parens_and_slashes():
    raw = "Học sinh / sinh viên (trình độ N5・JLPT)"
    out = normalize_vi_for_speech(raw)
    assert "Nờ năm" in out
    assert "N5" not in out
    assert "giây eo pi ti" in out.lower()
    assert "/" not in out
    assert "(" not in out
    assert "・" not in out


def test_compact_script_fits_overlong_input_within_budget():
    script = SpokenScript(
        shot_id="s01",
        ja_segments=[
            SpokenSegment(
                lang="ja",
                text="学生",
                synth_text="がくせい",
                reading_kana="がくせい",
                rate=0.88,
                pause_after_ms=400,
            ),
            SpokenSegment(
                lang="ja",
                text="私[わたし]は学生[がくせい]です。",
                synth_text="私は学生です。",
                reading_kana="わたしはがくせいです。",
                rate=0.92,
                pause_after_ms=250,
            ),
        ],
        vi_segments=[
            SpokenSegment(
                lang="vi",
                text=(
                    "Từ này nghĩa là học sinh, hay sinh viên đang theo học tại trường đại học hoặc cao đẳng. "
                    "Ví dụ trong câu giao tiếp hằng ngày: tôi hiện tại là sinh viên năm nhất ở Tokyo."
                ),
                rate=0.96,
                pause_after_ms=200,
            ),
        ],
    )
    compacted = compact_script_to_budget(script, budget_sec=6.75)
    assert compacted.estimated_total_sec <= 6.75
    for seg in compacted.all_segments:
        assert 0.85 <= seg.rate <= 1.08
    # Japanese segments remain intact; Vietnamese explanation gets trimmed first
    assert compacted.ja_segments[0].reading_kana == "がくせい"
    assert len(compacted.vi_segments[0].text) > 0


def test_fallback_rule_script_builds_pedagogical_phrasings():
    ctx = ShotContext(
        shot_id="s01",
        target_duration_sec=8.0,
        word="学生",
        reading="がくせい",
        meaning="học sinh, sinh viên",
        voiceover={
            "ja": "学生。私[わたし]は学生[がくせい]です。",
            "vi": "Học sinh, sinh viên. Tôi là sinh viên.",
        },
    )
    sc = fallback_rule_script(ctx)
    assert sc.ja_segments[0].reading_kana == "がくせい"
    assert sc.ja_segments[0].pause_after_ms >= 300
    assert "Nghĩa là" in sc.vi_segments[0].text
    assert sc.estimated_total_sec <= compute_vo_budget(8.0, 2)
