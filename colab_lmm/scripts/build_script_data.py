"""Build curated SpokenScript SFT dataset (Qwen3-4B QLoRA) from Noryokudo jlpt.sqlite."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

from motage.render.spoken import (
    ShotContext,
    SpokenScript,
    SpokenSegment,
    compact_script_to_budget,
    compute_vo_budget,
    estimate_segment_sec,
    normalize_vi_for_speech,
    strip_ruby_markup,
)

DEFAULT_DB = Path("/Volumes/SecondaryDisk/Kai-dev/noryokudo/data/jlpt.sqlite")
DEFAULT_HOLDOUT_WORDS = {"学生", "医者", "あなた", "いいえ", "はい"}

SYSTEM_PROMPT = (
    "Bạn là biên tập viên sư phạm tiếng Nhật–Việt cho video ngắn JLPT. "
    "Chuyển thẻ từ vựng đầu vào thành SpokenScript JSON gồm các cụm đọc tiếng Nhật rõ nhịp "
    "(từ khoá chậm pause 350ms rồi câu ví dụ) và giải thích tiếng Việt tự nhiên dễ nghe, "
    "phiên âm sẵn ký hiệu như N5 -> Nờ năm, và đảm bảo tổng thời lượng nằm gọn trong vo_budget_sec."
)


def _extract_level(levels_raw: str | None) -> str:
    try:
        arr = json.loads(levels_raw or "[]")
        if isinstance(arr, list) and arr:
            for lv in ("N5", "N4", "N3", "N2", "N1"):
                if lv in arr:
                    return lv
            return str(arr[0])
    except Exception:
        pass
    return "N5"


def _compact_meanings(meanings: list[str], max_items: int = 2) -> str:
    tokens: list[str] = []
    for item in meanings:
        for sub in item.split(","):
            s = normalize_vi_for_speech(sub).strip(" .")
            if s and s not in tokens:
                tokens.append(s)
            if len(tokens) >= max_items:
                break
        if len(tokens) >= max_items:
            break
    joined = ", ".join(tokens)
    if len(joined) > 1 and not joined[:2].isupper():
        joined = joined[0].lower() + joined[1:]
    return joined


def _end_punct(text: str) -> str:
    t = text.rstrip()
    return t if t.endswith((".", "!", "?")) else f"{t}."


def _build_pedagogical_script(
    shot_id: str,
    word: str,
    reading: str,
    meanings: list[str],
    level: str,
    ex_ja: str | None,
    ex_vi: str | None,
    target_duration_sec: float = 8.0,
) -> SpokenScript:
    ja_segs = [
        SpokenSegment(
            lang="ja",
            text=word,
            synth_text=reading or word,
            reading_kana=reading or word,
            rate=0.88,
            pause_after_ms=380 if ex_ja else 220,
        )
    ]
    if ex_ja:
        ja_segs.append(
            SpokenSegment(
                lang="ja",
                text=ex_ja,
                synth_text=strip_ruby_markup(ex_ja),
                reading_kana=None,
                rate=0.94,
                pause_after_ms=160,
            )
        )

    meaning_str = _compact_meanings(meanings, max_items=2)
    ex_vi_norm = normalize_vi_for_speech(ex_vi) if ex_vi else ""
    if ex_vi_norm:
        ex_body = ex_vi_norm[0].lower() + ex_vi_norm[1:] if len(ex_vi_norm) > 1 else ex_vi_norm
        variant = int(hashlib.sha1(word.encode("utf-8")).hexdigest()[:2], 16) % 3
        if variant == 0:
            vi_line = f"Nghĩa là {meaning_str}. Ví dụ: {_end_punct(ex_body)}"
        elif variant == 1:
            vi_line = f"Từ này nghĩa là {meaning_str}. Chẳng hạn: {_end_punct(ex_body)}"
        else:
            vi_line = f"Có nghĩa là {meaning_str}. Trong câu: {_end_punct(ex_body)}"
    else:
        vi_line = f"Nghĩa là {meaning_str}."

    vi_segs = [SpokenSegment(lang="vi", text=vi_line, synth_text=vi_line, rate=0.96, pause_after_ms=150)]
    budget = compute_vo_budget(target_duration_sec, num_tracks=2 if ja_segs and vi_segs else 1)
    return compact_script_to_budget(
        SpokenScript(shot_id=shot_id, ja_segments=ja_segs, vi_segments=vi_segs),
        budget_sec=budget,
    )


def build_dataset(
    db_path: Path = DEFAULT_DB,
    train_jsonl: Path = Path("colab_lmm/data/script_train.jsonl"),
    eval_jsonl: Path = Path("colab_lmm/data/script_eval.jsonl"),
    holdout_words: set[str] | None = None,
    limit: int = 2400,
) -> tuple[int, int]:
    """Query JLPT vocab + concise sentences and write train/eval JSONL files."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite DB not found: {db_path}")
    holdout = holdout_words if holdout_words is not None else DEFAULT_HOLDOUT_WORDS

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        vocab_rows = con.execute(
            """
            SELECT id, expression, reading, levels, gloss_vi
            FROM vocab
            WHERE gloss_vi IS NOT NULL AND gloss_vi != ''
              AND reading IS NOT NULL AND reading != ''
              AND (levels LIKE '%"N5"%' OR levels LIKE '%"N4"%' OR levels LIKE '%"N3"%')
            ORDER BY
              CASE
                WHEN levels LIKE '%"N5"%' THEN 1
                WHEN levels LIKE '%"N4"%' THEN 2
                ELSE 3
              END,
              id ASC
            LIMIT ?
            """,
            (limit * 2,),
        ).fetchall()

        sentence_rows = con.execute(
            """
            SELECT ja, vi FROM sentences
            WHERE vi IS NOT NULL AND vi != ''
              AND length(ja) BETWEEN 6 AND 34
              AND length(vi) >= 8
            ORDER BY
              CASE level_est WHEN 'N5' THEN 1 WHEN 'N4' THEN 2 WHEN 'N3' THEN 3 ELSE 4 END,
              length(ja) ASC
            """
        ).fetchall()
        sentence_pool = [
            (str(r["ja"]).strip(), str(r["vi"]).strip())
            for r in sentence_rows
            if not any(ch in str(r["ja"]) for ch in "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮【】（）()0123456789０１２３４５６７８９")
            and estimate_segment_sec(str(r["ja"]).strip(), "ja") <= 3.5
        ]

        train_records: list[dict] = []
        eval_records: list[dict] = []
        seen_words: set[str] = set()

        for row in vocab_rows:
            word = str(row["expression"]).strip()
            if not word or word in seen_words or "~" in word or "～" in word:
                continue
            try:
                meanings = [str(m).strip() for m in json.loads(row["gloss_vi"]) if str(m).strip()]
            except Exception:
                meanings = [str(row["gloss_vi"]).strip()]
            if not meanings:
                continue

            level = _extract_level(row["levels"])
            ex_ja = None
            ex_vi = None
            for cand_ja, cand_vi in sentence_pool:
                if word in cand_ja and cand_ja.endswith(("。", "？", "！")) and len(cand_vi.split()) >= 3:
                    ex_ja, ex_vi = cand_ja, cand_vi
                    break
            if ex_ja is None:
                for cand_ja, cand_vi in sentence_pool:
                    if word in cand_ja:
                        ex_ja, ex_vi = cand_ja, cand_vi
                        break
            reading = str(row["reading"]).strip()
            shot_id = f"v{row['id']}"

            ctx = ShotContext(
                shot_id=shot_id,
                level=level,
                target_duration_sec=8.0,
                word=word,
                reading=reading,
                meaning=", ".join(meanings[:2]),
                voiceover={
                    "ja": f"{word}。{ex_ja}" if ex_ja else f"{word}。",
                    "vi": f"{', '.join(meanings[:2])}. {ex_vi}" if ex_vi else ", ".join(meanings[:2]),
                },
            )
            script = _build_pedagogical_script(
                shot_id=shot_id,
                word=word,
                reading=reading,
                meanings=meanings,
                level=level,
                ex_ja=ex_ja,
                ex_vi=ex_vi,
                target_duration_sec=8.0,
            )
            user_payload = {
                **ctx.model_dump(mode="json"),
                "vo_budget_sec": compute_vo_budget(ctx.target_duration_sec, 2),
            }
            record = {
                "word": word,
                "level": level,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                    {"role": "assistant", "content": script.model_dump_json()},
                ],
            }
            seen_words.add(word)
            is_holdout = word in holdout or (len(eval_records) < 120 and len(seen_words) % 20 == 0)
            if word in holdout or (is_holdout and len(train_records) >= 1):
                eval_records.append(record)
            else:
                train_records.append(record)
            if len(train_records) >= limit and all(w in seen_words for w in holdout):
                break
    finally:
        con.close()

    train_jsonl.parent.mkdir(parents=True, exist_ok=True)
    eval_jsonl.parent.mkdir(parents=True, exist_ok=True)
    train_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_records) + ("\n" if train_records else ""),
        encoding="utf-8",
    )
    eval_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_records) + ("\n" if eval_records else ""),
        encoding="utf-8",
    )
    return len(train_records), len(eval_records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Qwen3-4B SpokenScript dataset from jlpt.sqlite")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--train-out", type=Path, default=Path("colab_lmm/data/script_train.jsonl"))
    parser.add_argument("--eval-out", type=Path, default=Path("colab_lmm/data/script_eval.jsonl"))
    parser.add_argument("--limit", type=int, default=2400)
    args = parser.parse_args(argv)
    n_train, n_eval = build_dataset(args.db, args.train_out, args.eval_out, limit=args.limit)
    print(f"OK: built script dataset -> train={n_train}, eval={n_eval}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
