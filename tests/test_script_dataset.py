"""Tests for building the pedagogical SpokenScript SFT dataset from jlpt.sqlite."""
import json
import sqlite3
from pathlib import Path

from colab_lmm.scripts.build_script_data import build_dataset
from motage.render.spoken import SpokenScript, compute_vo_budget


def _make_sample_db(db_path: Path) -> None:
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE vocab (
            id INTEGER PRIMARY KEY,
            expression TEXT,
            reading TEXT,
            furigana TEXT,
            levels TEXT,
            gloss_vi TEXT
        );
        CREATE TABLE sentences (
            id TEXT PRIMARY KEY,
            ja TEXT,
            en TEXT,
            vi TEXT,
            level_est TEXT,
            n_chars INTEGER
        );
        """
    )
    rows_v = [
        (1, "学生", "がくせい", '[{"ruby":"学","rt":"がく"},{"ruby":"生","rt":"せい"}]', '["N5"]', '["học sinh", "sinh viên"]'),
        (2, "医者", "いしゃ", '[{"ruby":"医","rt":"い"},{"ruby":"者","rt":"しゃ"}]', '["N5"]', '["bác sĩ"]'),
        (3, "学校", "がっこう", '[{"ruby":"学","rt":"がく"},{"ruby":"校","rt":"こう"}]', '["N5"]', '["trường học"]'),
        (4, "先生", "せんせい", '[{"ruby":"先","rt":"せん"},{"ruby":"生","rt":"せい"}]', '["N5"]', '["giáo viên (cấp N5)"]'),
        (5, "日本", "にほん", '[{"ruby":"日","rt":"に"},{"ruby":"本","rt":"ほん"}]', '["N5"]', '["Nhật Bản / nước Nhật"]'),
    ]
    con.executemany("INSERT INTO vocab VALUES (?,?,?,?,?,?)", rows_v)
    rows_s = [
        ("s1", "私は学生です。", "I am a student.", "Tôi là sinh viên.", "N5", 8),
        ("s2", "父は医者です。", "My father is a doctor.", "Cha tôi là bác sĩ.", "N5", 7),
        ("s3", "毎日学校へ行きます。", "I go to school.", "Mỗi ngày tôi đến trường.", "N5", 11),
        ("s4", "先生は優しいです。", "Teacher is kind.", "Giáo viên rất hiền.", "N5", 9),
        ("s5", "日本へ行きたいです。", "I want to go to Japan.", "Tôi muốn đi Nhật.", "N5", 10),
    ]
    con.executemany("INSERT INTO sentences VALUES (?,?,?,?,?,?)", rows_s)
    con.commit()
    con.close()


def test_build_dataset_enforces_holdout_and_duration_budget(tmp_path: Path):
    db = tmp_path / "jlpt.sqlite"
    _make_sample_db(db)
    train_out = tmp_path / "train.jsonl"
    eval_out = tmp_path / "eval.jsonl"

    n_train, n_eval = build_dataset(
        db_path=db,
        train_jsonl=train_out,
        eval_jsonl=eval_out,
        holdout_words={"学生", "医者", "あなた", "いいえ", "はい"},
        limit=100,
    )
    assert n_train == 3
    assert n_eval == 2

    train_records = [json.loads(line) for line in train_out.read_text(encoding="utf-8").splitlines()]
    eval_records = [json.loads(line) for line in eval_out.read_text(encoding="utf-8").splitlines()]

    assert not any(r["word"] in {"学生", "医者"} for r in train_records)
    assert {r["word"] for r in eval_records} == {"学生", "医者"}

    budget = compute_vo_budget(8.0, num_tracks=2)
    for rec in [*train_records, *eval_records]:
        assert [m["role"] for m in rec["messages"]] == ["system", "user", "assistant"]
        script = SpokenScript.model_validate_json(rec["messages"][2]["content"])
        assert script.estimated_total_sec <= budget
        assert all("N5" not in seg.text for seg in script.vi_segments)
