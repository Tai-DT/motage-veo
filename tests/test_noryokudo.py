from pathlib import Path

import pytest

from motage.data import noryokudo


def test_load_n5_lesson1_if_present():
    if not (noryokudo.DEFAULT_ROOT / "data" / "jlpt.sqlite").exists():
        pytest.skip("Noryokudo dataset not present")
    title, items = noryokudo.load_lesson("N5", 1, limit=5)
    assert "Bài 1" in title
    assert [i.word for i in items] == ["学生", "医者", "あなた", "いいえ", "はい"]
    assert all(i.meanings for i in items)
    assert items[0].furigana_ruby == "学[がく]生[せい]"
