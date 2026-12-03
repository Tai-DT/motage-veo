# jp_vocab — shot-list guide for Antigravity

One vocabulary word per shot (3–8 shots). Source words from the Noryokudo export when available
(`motage.data` loader not yet built — paste words manually into the shot list for now).

Per shot:
- `overlay: {kind: word_card, word, reading, meaning}` — kanji, hiragana reading, Vietnamese meaning.
- `voiceover: {ja: <word>, vi: <meaning>}` — JA voice says the word, then VI voice says the meaning.
- `subtitle: {ja: <example sentence>}` — a short JLPT-level example with furigana markup
  `漢字[かんじ]` on every kanji word. Keep it ≤ 16 characters per line.
- `prompt` — a realistic scene that *shows* the word's meaning in a Japanese setting. Start with
  `Vertical 9:16`, end with `no text`. No signage or written words in the scene description.

Accuracy rules: readings must be correct hiragana; meanings in natural Vietnamese; example sentences
must use the word in its common sense for the target JLPT level.
