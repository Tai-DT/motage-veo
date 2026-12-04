"""Tests for deterministic Japanese Kanji reading guard."""
from colab_lmm.server.guard_ja import (
    MorphToken,
    extract_ruby_readings,
    guard_ja_segment,
    katakana_to_hiragana,
)


class FakeAnalyzer:
    def __init__(self, mapping: dict[str, list[MorphToken]]):
        self.mapping = mapping

    def tokenize(self, text: str) -> list[MorphToken]:
        return self.mapping.get(text, [MorphToken(text, "")])


def test_katakana_to_hiragana_normalizes_fullwidth_kana():
    assert katakana_to_hiragana("ガクセイ・コンピュータ") == "がくせい・こんぴゅーた"


def test_extract_ruby_readings_parses_inline_furigana():
    assert extract_ruby_readings("私[わたし]は学生[がくせい]です。") == [
        ("私", "わたし"),
        ("は", None),
        ("学生", "がくせい"),
        ("です。", None),
    ]


def test_homograph_keyword_mismatch_forces_kana():
    an = FakeAnalyzer({"大家": [MorphToken("大家", "オオヤ")]})
    synth_text, kana, replaced = guard_ja_segment(
        "大家", an, expected_word="大家", expected_reading="たいか"
    )
    assert replaced is True
    assert synth_text == "たいか"
    assert kana == "たいか"


def test_matching_keyword_preserves_kanji_for_natural_prosody():
    an = FakeAnalyzer({"学生": [MorphToken("学生", "ガクセイ")]})
    synth_text, kana, replaced = guard_ja_segment(
        "学生", an, expected_word="学生", expected_reading="がくせい"
    )
    assert replaced is False
    assert synth_text == "学生"
    assert kana == "がくせい"


def test_sentence_ruby_tag_mismatch_replaces_only_wrong_kanji():
    ruby = "一日[ついたち]に日本[にほん]へ行[い]く。"
    an = FakeAnalyzer({
        "一日に日本へ行く。": [
            MorphToken("一日", "イチニチ"),
            MorphToken("に", "ニ"),
            MorphToken("日本", "ニホン"),
            MorphToken("へ", "ヘ"),
            MorphToken("行く", "イク"),
            MorphToken("。", "。"),
        ]
    })
    synth_text, kana, replaced = guard_ja_segment(ruby, an)
    assert replaced is True
    assert synth_text.startswith("ついたちに")
    assert "日本" in synth_text
    assert kana == "ついたちににほんへいく。"
