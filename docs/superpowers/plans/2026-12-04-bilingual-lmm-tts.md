# Bilingual VI+JA LMM & Dual-Engine Colab TTS Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and train a commercially clean (`Apache 2.0` / `MIT` / `BSD-3-Clause` / `CC0 1.0`) 3-layer bilingual Vietnamese+Japanese LMM+TTS pipeline running on Google Colab L4 (`Qwen3-4B` script rewriter + `fugashi` Kanji guard + `VieNeu-TTS` LoRA & `Qwen3-TTS-1.7B` SFT/LoRA sharing one `teacher_ref.wav` + ASR self-check gate) and integrate it cleanly into `motage`.

**Architecture:** `motage/render/tts.py` preserves `SynthFn` backward compatibility while passing structured `ShotContext` metadata (`word`, `reading`, `meaning`, `duration`, `voiceover`) to a Colab L4 FastAPI service reachable via `colab ssh --proxy-mode`. On Colab, Layer 1 (`Qwen3-4B` QLoRA + `fugashi` guard) normalizes raw N5 cards into budgeted `SpokenScript` segments; Layer 2 synthesizes Vietnamese via `VieNeu-TTS` LoRA and Japanese via `Qwen3-TTS-1.7B` SFT anchored to one speaker's `teacher_ref.wav`, matched at `-16 LUFS`; Layer 3 verifies output pronunciation via `kotoba-whisper-v2.0` + `whisper-large-v3-turbo` with automatic kana/simplify retry before returning cached audio to `motage`.

**Tech Stack:** Python >=3.12 (`uv`), Pydantic v2, PyYAML, ffmpeg/ffprobe, PyTorch + CUDA (`bf16`), `transformers`, `peft`, `bitsandbytes`, `qwen-tts`, `vieneu`, `fugashi` (`unidic-lite`), `fastapi`, `uvicorn`, `google-colab-cli`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-04-bilingual-lmm-tts-design.md`

## Global Constraints
- 100% commercial-safe licenses only (`Apache 2.0`, `MIT`, `BSD-3-Clause`, `CC0 1.0`, `CC-BY`); strictly reject `VieNeu-TTS-1000h`, `VIVOS`, `PhoAudiobook`, `capleaf/viVoice`, `JVS audio`, `JSUT`, `F5-TTS-VI`, and `Qwen2.5-3B`.
- Single consistent teacher voice (`teacher_ref.wav` from one speaker in `pnnbao-ump/VieNeu-TTS-140h`, `Apache 2.0`) shared across both `VieNeu-TTS` (VI) and `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (JA).
- Colab L4 (`24 GB VRAM`, `bf16`) for training & serving; never interfere with active Colab session `noryokudo-enrich`; stop `motage` GPU sessions promptly when idle to protect the `290.02 compute units` balance.
- `compose.shot_segment()` constants: `LEAD = 0.4s`, `GAP = 0.35s`, `TAIL = 0.5s`; two-track spoken total must satisfy `dur(ja) + dur(vi) <= target_duration_sec - 1.25s` (`6.75s` for `8.0s` shot) to prevent freeze-tail padding.
- `Qwen3-TTS-12Hz-1.7B-Base` training uses `--lr 2e-6` with identical `ref_audio = teacher_ref.wav` on all JSONL items (to prevent speedup/loop artifacts).
- `SynthFn = Callable[[str, str, Path], tuple[Path, float]]` remains valid for existing `motage` callers and unit tests.
- Every shot TTS output goes through LUFS normalization (`-16 LUFS`, true peak `-1.5 dBTP`) and `80 Hz` high-pass filter before delivery.
- Zero new Google Flow Veo credits spent during A/B re-render of `projects/n5-l01-test`.

## Review Focus
1. Homograph Kanji mismatch or contradictory `[base][rt]` ruby tag in `example_ja` -> `guard_ja` must force hiragana `synth_text` on the mismatched token without mutating subtitle Kanji+furigana (pinned in Task 3).
2. Spoken script exceeding `vo_budget_sec` (`6.75s` on an `8.0s` shot) -> `compact_script_to_budget()` trims optional explanatory clauses or nudges `rate` inside `[0.88, 1.08]` until estimated duration fits `vo_budget_sec` (pinned in Task 2).
3. Bad TTS clip (ASR KER/CER too high or silent/truncated output) -> `asr_gate` retries up to `2` times switching JA text to pure `reading_kana` at `0.94x` speed and never enters an infinite loop (pinned in Task 4).
4. Colab server unreachable, HTTP 5xx, or truncated download -> `tts.synth()` never leaves or returns corrupted partial files in cache; raises typed `TTSError` under strict mode and falls back cleanly only when `MOTAGE_TTS_FALLBACK=edge` (pinned in Task 5).
5. Any restricted `NC` / gated dataset or `Qwen2.5-3B` accidentally placed in training manifest or model config -> `license_audit.py` exits non-zero listing the offending ID before any GPU compute runs (pinned in Task 1).

---

### Task 1: License Allowlist & Audit Gate
**Files:**
- Create: `colab_lmm/__init__.py`
- Create: `colab_lmm/eval/__init__.py`
- Create: `colab_lmm/eval/license_audit.py`
- Test: `tests/test_license_audit.py`

**Interfaces:**
- Consumes: list of model/dataset repo IDs in `colab_lmm/eval/license_audit.py`
- Produces: `LicenseEntry(id: str, role: str, license: str, commercial_ok: bool, source_note: str)`, `audit_manifest(entries: list[str]) -> tuple[bool, list[str]]`, `write_audit_report(out_path: Path) -> Path`, CLI `python -m colab_lmm.eval.license_audit --out LICENSE_AUDIT.md`

- [ ] **Step 1: Write the failing test**
```python
from pathlib import Path
from colab_lmm.eval.license_audit import audit_manifest, DEFAULT_STACK_IDS, write_audit_report

def test_default_stack_passes_commercial_audit():
    ok, violations = audit_manifest(DEFAULT_STACK_IDS)
    assert ok is True
    assert violations == []

def test_forbidden_nc_assets_are_rejected():
    for bad in [
        "pnnbao-ump/VieNeu-TTS-1000h",
        "thivux/phoaudiobook",
        "capleaf/viVoice",
        "vivos",
        "Qwen/Qwen2.5-3B-Instruct",
        "sarulab/jvs_corpus",
    ]:
        ok, violations = audit_manifest([*DEFAULT_STACK_IDS, bad])
        assert ok is False
        assert any(bad.lower() in v.lower() for v in violations)

def test_write_audit_report(tmp_path: Path):
    out = write_audit_report(tmp_path / "LICENSE_AUDIT.md")
    text = out.read_text(encoding="utf-8")
    assert "Apache 2.0" in text
    assert "CC-BY-NC" in text
```
- [ ] **Step 2: Run test to verify it fails**
Run: `uv run pytest tests/test_license_audit.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'colab_lmm'`)
- [ ] **Step 3: Implement `colab_lmm/eval/license_audit.py`** with exact allowlist (`Qwen/Qwen3-4B`, `pnnbao-ump/VieNeu-TTS`, `pnnbao-ump/VieNeu-TTS-140h`, `SEACrowd/bud500`, `linhtran92/viet_bud500`, `Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `Qwen/Qwen3-TTS-Tokenizer-12Hz`, `hexgrad/Kokoro-82M`, `mozilla-foundation/common_voice_16_1`, `kotoba-tech/kotoba-whisper-v2.0`, `openai/whisper-large-v3-turbo`, `vinai/PhoWhisper-medium`) and explicit blocklist substrings for forbidden `NC`/research-only IDs (`vieneu-tts-1000h`, `phoaudiobook`, `vivoice`, `vivos`, `vlsp`, `jvs`, `jsut`, `f5-tts-vi`, `qwen2.5-3b`, `qwen2.5-72b`), fail-closed on unknown IDs.
- [ ] **Step 4: Run test to verify it passes**
Run: `uv run pytest tests/test_license_audit.py -v`
Expected: PASS (3 passed)
- [ ] **Step 5: Commit**
```bash
git add colab_lmm tests/test_license_audit.py
git commit -m "feat: add commercial license allowlist and audit gate"
```

---

### Task 2: SpokenScript Schema, Normalizers & Duration Budgeter
**Files:**
- Create: `src/motage/render/spoken.py`
- Test: `tests/test_spoken.py`

**Interfaces:**
- Consumes: `Shot` / `Overlay` fields (`word`, `reading`, `meaning`, `duration`, `voiceover`)
- Produces: `ShotContext`, `SpokenSegment`, `SpokenScript`, `compute_vo_budget(duration_sec: float, num_tracks: int = 2) -> float`, `normalize_vi_for_speech(text: str) -> str`, `estimate_segment_sec(text: str, lang: str, rate: float = 1.0) -> float`, `compact_script_to_budget(script: SpokenScript, budget_sec: float) -> SpokenScript`, `fallback_rule_script(ctx: ShotContext) -> SpokenScript`

- [ ] **Step 1: Write the failing test**
```python
from motage.render.spoken import (
    ShotContext,
    SpokenSegment,
    SpokenScript,
    compute_vo_budget,
    normalize_vi_for_speech,
    compact_script_to_budget,
    fallback_rule_script,
)

def test_vo_budget_matches_compose_constants():
    # LEAD=0.4 + TAIL=0.5 + GAP=0.35 => 8.0 - 1.25 = 6.75
    assert compute_vo_budget(8.0, num_tracks=2) == 6.75

def test_normalize_vi_for_speech_handles_n5_parens_and_slashes():
    raw = "Học sinh / sinh viên (trình độ N5・JLPT)"
    out = normalize_vi_for_speech(raw)
    assert "Nờ năm" in out
    assert "N5" not in out
    assert "/" not in out
    assert "(" not in out

def test_compact_script_fits_overlong_input_within_budget():
    script = SpokenScript(
        shot_id="s01",
        ja_segments=[
            SpokenSegment(lang="ja", text="学生", synth_text="がくせい", reading_kana="がくせい", rate=0.88, pause_after_ms=400),
            SpokenSegment(lang="ja", text="私は学生です。", synth_text="私は学生です。", reading_kana="わたしはがくせいです。", rate=0.92, pause_after_ms=200),
        ],
        vi_segments=[
            SpokenSegment(
                lang="vi",
                text="Từ này nghĩa là học sinh, sinh viên đang theo học tại trường đại học hoặc cao đẳng. Ví dụ trong câu đầy đủ: tôi hiện tại là một sinh viên năm nhất rất chăm chỉ.",
                rate=0.96,
                pause_after_ms=150,
            ),
        ],
    )
    compacted = compact_script_to_budget(script, budget_sec=6.75)
    assert compacted.estimated_total_sec <= 6.75
    for seg in compacted.all_segments:
        assert 0.85 <= seg.rate <= 1.08

def test_fallback_rule_script_builds_pedagogical_phrasings():
    ctx = ShotContext(
        shot_id="s01", target_duration_sec=8.0, word="学生", reading="がくせい",
        meaning="học sinh, sinh viên",
        voiceover={"ja": "学生。私[わたし]は学生[がくせい]です。", "vi": "Học sinh, sinh viên. Tôi là sinh viên."},
    )
    sc = fallback_rule_script(ctx)
    assert sc.ja_segments[0].reading_kana == "がくせい"
    assert "Nghĩa là" in sc.vi_segments[0].text
    assert sc.estimated_total_sec <= compute_vo_budget(8.0, 2)
```
- [ ] **Step 2: Run test to verify it fails**
Run: `uv run pytest tests/test_spoken.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'motage.render.spoken'`)
- [ ] **Step 3: Implement `src/motage/render/spoken.py`** with deterministic Vietnamese speech normalization (`N1`..`N5` -> `"Nờ một"`..`"Nờ năm"`, `JLPT`, parenthetical notes removal/comma smoothing, `/` -> `, `, `・` -> space), conservative mora/syllable duration estimation (~`5.8` JA moras/sec and ~`4.2` VI syllables/sec scaled by `rate` + `pause_after_ms`), and greedy budget compaction (tighten VI filler first, trim pause down to `120ms`, bump VI rate up to `1.06` keeping JA `<= 0.98`).
- [ ] **Step 4: Run test to verify it passes**
Run: `uv run pytest tests/test_spoken.py -v`
Expected: PASS (4 passed)
- [ ] **Step 5: Commit**
```bash
git add src/motage/render/spoken.py tests/test_spoken.py
git commit -m "feat: add SpokenScript schema, VI speech normalizer, and duration budgeter"
```

---

### Task 3: Japanese Kanji Reading Guard
**Files:**
- Create: `colab_lmm/server/__init__.py`
- Create: `colab_lmm/server/guard_ja.py`
- Test: `tests/test_guard_ja.py`

**Interfaces:**
- Consumes: `SpokenSegment` (`text`, `synth_text`, `reading_kana`), keyword `word` + `expected_reading`, optional `[base][rt]` ruby string
- Produces: `MorphToken(surface: str, reading_kana: str)`, `MorphAnalyzer` protocol, `katakana_to_hiragana(s: str) -> str`, `strip_ruby_tags(s: str) -> str`, `extract_ruby_readings(ruby_text: str) -> list[tuple[str, str]]`, `guard_ja_segment(text: str, analyzer: MorphAnalyzer, expected_word: str | None = None, expected_reading: str | None = None) -> tuple[str, str, bool]` (returns `(synth_text, reading_kana, replaced)`).

- [ ] **Step 1: Write the failing test**
```python
from colab_lmm.server.guard_ja import (
    MorphToken,
    guard_ja_segment,
    katakana_to_hiragana,
    extract_ruby_readings,
)

class FakeAnalyzer:
    def __init__(self, mapping):
        self.mapping = mapping
    def tokenize(self, text: str) -> list[MorphToken]:
        return self.mapping[text]

def test_homograph_keyword_mismatch_forces_kana():
    # Simulate fugashi misreading 大家 as おおや instead of expected たいか
    an = FakeAnalyzer({"大家": [MorphToken("大家", "オオヤ")]})
    synth_text, kana, replaced = guard_ja_segment("大家", an, expected_word="大家", expected_reading="たいか")
    assert replaced is True
    assert synth_text == "たいか"
    assert kana == "たいか"

def test_sentence_ruby_tag_mismatch_replaces_only_wrong_kanji():
    ruby = "一日[ついたち]に日本[にほん]へ行く。"
    an = FakeAnalyzer({
        "一日に日本へ行く。": [
            MorphToken("一日", "イチニチ"),  # wrong for ついたち!
            MorphToken("に", "ニ"),
            MorphToken("日本", "ニホン"),     # matches!
            MorphToken("へ", "ヘ"),
            MorphToken("行く", "イク"),
            MorphToken("。", "。"),
        ]
    })
    synth_text, kana, replaced = guard_ja_segment(ruby, an)
    assert replaced is True
    assert synth_text.startswith("ついたちに")
    assert "日本" in synth_text  # matching kanji preserved for natural prosody
    assert kana == "ついたちににほんへいく。"
```
- [ ] **Step 2: Run test to verify it fails**
Run: `uv run pytest tests/test_guard_ja.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'colab_lmm.server'`)
- [ ] **Step 3: Implement `colab_lmm/server/guard_ja.py`** including `FugashiAnalyzer` (lazy-importing `fugashi.Tagger` so local tests work with `FakeAnalyzer` or real `fugashi` seamlessly), `katakana_to_hiragana`, ruby bracket parsing, and selective mismatched-token kana substitution.
- [ ] **Step 4: Run test to verify it passes**
Run: `uv run pytest tests/test_guard_ja.py -v`
Expected: PASS (2+ passed)
- [ ] **Step 5: Commit**
```bash
git add colab_lmm/server/__init__.py colab_lmm/server/guard_ja.py tests/test_guard_ja.py
git commit -m "feat: add deterministic fugashi Kanji reading guard"
```

---

### Task 4: Acoustic Stitcher & ASR Verification Gate
**Files:**
- Create: `colab_lmm/server/stitcher.py`
- Create: `colab_lmm/server/asr_gate.py`
- Test: `tests/test_stitcher_and_asr.py`

**Interfaces:**
- Consumes: `SpokenSegment`, synthesized chunk `.wav` paths, `ffmpeg`
- Produces: `measure_lufs(wav: Path) -> tuple[float, float]` (`(integrated_lufs, true_peak_db)`), `normalize_segment_wav(src: Path, dst: Path, pause_after_ms: int = 0) -> Path`, `stitch_wavs(wavs_with_pauses: list[tuple[Path, int]], out: Path) -> Path`, `cer(hyp: str, ref: str, keep_vi_tones: bool = True) -> float`, `synthesize_with_asr_gate(synth_once, transcribe, seg: SpokenSegment, max_retries: int = 2, max_ker_ja: float = 0.05, max_cer_vi: float = 0.08) -> tuple[Path, dict]`

- [ ] **Step 1: Write the failing test**
```python
import subprocess
from pathlib import Path
from motage.render.spoken import SpokenSegment
from colab_lmm.server.stitcher import normalize_segment_wav, stitch_wavs, measure_lufs
from colab_lmm.server.asr_gate import cer, synthesize_with_asr_gate

def _tone(path: Path, dur: float = 0.6):
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}:sample_rate=24000", str(path)],
        check=True,
    )

def test_stitch_wavs_normalizes_around_minus16_lufs(tmp_path: Path):
    w1, w2 = tmp_path / "a.wav", tmp_path / "b.wav"
    _tone(w1, 0.5)
    _tone(w2, 0.5)
    out = stitch_wavs([(w1, 250), (w2, 100)], tmp_path / "out.wav")
    assert out.exists()
    lufs, tp = measure_lufs(out)
    assert -18.5 <= lufs <= -13.5
    assert tp <= -1.0

def test_asr_gate_switches_ja_to_kana_and_caps_retries(tmp_path: Path):
    calls = []
    def fake_synth(text: str, lang: str, rate: float) -> Path:
        p = tmp_path / f"try_{len(calls)}.wav"
        _tone(p, 0.4)
        calls.append((text, lang, rate))
        return p
    # Attempt 0 returns wrong kanji reading, Attempt 1 returns exact kana
    transcripts = iter(["おおや", "たいか"])
    seg = SpokenSegment(lang="ja", text="大家", synth_text="大家", reading_kana="たいか", rate=0.92, pause_after_ms=200)
    out, report = synthesize_with_asr_gate(fake_synth, lambda p, lang: next(transcripts), seg, max_retries=2)
    assert out.exists()
    assert len(calls) == 2
    assert calls[1][0] == "たいか"  # switched to pure kana on retry
    assert calls[1][2] < 0.92        # slowed down slightly
    assert report["passed"] is True

def test_vi_cer_detects_tone_mismatch():
    assert cer("bác sĩ", "bạc sĩ", keep_vi_tones=True) > 0.1
    assert cer("bác sĩ", "bác sĩ", keep_vi_tones=True) == 0.0
```
- [ ] **Step 2: Run test to verify it fails**
Run: `uv run pytest tests/test_stitcher_and_asr.py -v`
Expected: FAIL (`ModuleNotFoundError`)
- [ ] **Step 3: Implement `stitcher.py` & `asr_gate.py`** using ffmpeg (`highpass=f=80`, `loudnorm=I=-16:TP=-1.5:LRA=7`, `afade` 20ms edges, silence padding via `apad`, concatenation at `24000 Hz mono`) and Levenshtein CER preserving Vietnamese Unicode diacritics (`unicodedata.normalize("NFC", ...)`), plus retry controller bounded by `max_retries`.
- [ ] **Step 4: Run test to verify it passes**
Run: `uv run pytest tests/test_stitcher_and_asr.py -v`
Expected: PASS (3 passed)
- [ ] **Step 5: Commit**
```bash
git add colab_lmm/server/stitcher.py colab_lmm/server/asr_gate.py tests/test_stitcher_and_asr.py
git commit -m "feat: add -16 LUFS acoustic stitcher and ASR self-check retry gate"
```

---

### Task 5: `motage` Colab TTS Client, Cache & `compose.py` Integration
**Files:**
- Modify: `src/motage/render/tts.py:1-40`
- Modify: `src/motage/render/compose.py:90-115`
- Test: `tests/test_tts_colab_client.py`

**Interfaces:**
- Consumes: `ShotContext`, Colab FastAPI `/v1/synth_shot` (`{"context": ..., "lang": "ja"|"vi"} -> WAV bytes` or `{"tracks": {"ja": ..., "vi": ...}}`), `edge-tts` fallback
- Produces: `TTSError(RuntimeError)`, `synth_shot_tracks(ctx: ShotContext, out_dir: Path) -> dict[str, tuple[Path, float]]`, `tts.synth(text: str, lang: str, out_dir: Path, rate: str = "+0%", context: ShotContext | None = None) -> tuple[Path, float]`

- [ ] **Step 1: Write the failing test** using Python's stdlib `http.server` on an ephemeral localhost port (no external test deps, real HTTP!), testing:
  1. Successful Colab HTTP call -> cached on disk so 2nd call hits cache without HTTP request.
  2. Colab HTTP 500 -> strict mode raises `TTSError`, writes NO corrupted file in `out_dir`; fallback mode (`MOTAGE_TTS_FALLBACK=edge` mocked) recovers cleanly.
  3. `compose.shot_segment()` passes `ShotContext` (`word`, `reading`, `meaning`, `duration`) when using the default `tts` synth while preserving custom `synth: SynthFn` injection in existing `test_render.py`.
- [ ] **Step 2: Run test to verify it fails**
Run: `uv run pytest tests/test_tts_colab_client.py -v`
Expected: FAIL (`ImportError` / missing `TTSError`)
- [ ] **Step 3: Update `src/motage/render/tts.py` & `src/motage/render/compose.py`** and run full test suite (`uv run pytest -q`) ensuring all 21 existing tests + new tests pass!
- [ ] **Step 4: Commit**
```bash
git add src/motage/render/tts.py src/motage/render/compose.py tests/test_tts_colab_client.py
git commit -m "feat: add Colab TTS HTTP client, atomic cache, and ShotContext wiring"
```

---

### Task 6: Extract Noryokudo JLPT Pedagogical Script Dataset (`02_build_script_data.py`)
**Files:**
- Create: `colab_lmm/scripts/__init__.py`
- Create: `colab_lmm/scripts/02_build_script_data.py`
- Test: `tests/test_script_dataset.py`

**Interfaces:**
- Consumes: `/Volumes/SecondaryDisk/Kai-dev/noryokudo/data/jlpt.sqlite` + `curriculum_ledger.json` (read-only)
- Produces: `build_dataset(db_path: Path, ledger_path: Path, out_jsonl: Path, eval_jsonl: Path, limit: int = 2500) -> tuple[int, int]` producing `Qwen3-4B` SFT messages JSONL (`messages: [system, user, assistant(SpokenScript JSON)]`) audited via `compact_script_to_budget()` and verified to have zero budget violations.

- [ ] **Step 1: Write failing test** against a synthetic tiny SQLite DB fixture checking schema, normalization of `N5`, kana integrity, and strict holdout split of `n5-l01-test` 5 words (`学生`, `医者`, `あなた`, `いいえ`, `はい`) into `eval_jsonl` (never leaked into `train_jsonl`!).
- [ ] **Step 2: Implement & test `02_build_script_data.py`**, run on live Noryokudo DB to generate `colab_lmm/data/script_train.jsonl` + `colab_lmm/data/script_eval.jsonl` (git-ignored large artifacts or compact checked-in manifests).
- [ ] **Step 3: Commit** code & tests.

---

### Task 7: Colab GPU Training Scripts, FastAPI Server & Eval Suite
**Files:**
- Create: `colab_lmm/scripts/01_curate_vi_speaker.py`
- Create: `colab_lmm/scripts/03_train_script_lmm.py`
- Create: `colab_lmm/scripts/04_train_vieneu_lora.py`
- Create: `colab_lmm/scripts/05_curate_ja_corpus.py`
- Create: `colab_lmm/scripts/06_train_qwen3_tts.py`
- Create: `colab_lmm/server/app.py`
- Create: `colab_lmm/eval/run_eval.py`
- Test: `tests/test_server_app.py`

**Interfaces:**
- FastAPI `app.py` endpoints:
  - `GET /health` -> `{"ok": true, "models": {...}, "vram_gb": ...}`
  - `POST /v1/synth_shot` (`{"context": ShotContext, "lang": "ja"|"vi"}`) -> `audio/wav` bytes + headers `X-ASR-KER`, `X-LUFS`, `X-Retries`, `X-Kana-Guarded`.
- Test `/health` & `/v1/synth_shot` locally with `fastapi.testclient` / injected fake backends so server routing, `guard_ja`, `stitcher`, and `asr_gate` integration are verified offline before deploying to Colab L4!
- [ ] **Step 1-4: TDD server app & dry-run syntax/import verification on scripts**, run `uv run pytest -q`, commit.

---

### Task 8: Provision Colab L4, Curate Data, Train 3 Models, Eval Gates & A/B `n5-l01-test`
- [ ] **Step 1:** Run `uv run python -m colab_lmm.eval.license_audit --out colab_lmm/LICENSE_AUDIT.md` (must exit 0).
- [ ] **Step 2:** Provision L4 VM (`colab new -s motage-tts-train --gpu L4`) and install Colab deps cleanly (`qwen-tts`, `vieneu`, `peft`, `transformers`, `accelerate`, `bitsandbytes`, `fugashi[unidic-lite]`, `faster-whisper` / `transformers` ASR, `fastapi`, `uvicorn`).
- [ ] **Step 3:** Run `01_curate_vi_speaker.py` -> inspect selected speaker quality from `VieNeu-TTS-140h` (`teacher_ref.wav` + download sample locally to listen/verify!), run `04_train_vieneu_lora.py`.
- [ ] **Step 4:** Run `03_train_script_lmm.py` (`Qwen3-4B` QLoRA on `script_train.jsonl`).
- [ ] **Step 5:** Run `05_curate_ja_corpus.py` (clean Japanese learner corpus distilled & filtered by `kotoba-whisper-v2.0` + speaker cosine similarity) + `06_train_qwen3_tts.py` (`--lr 2e-6`, `bf16`, single `teacher_ref.wav`).
- [ ] **Step 6:** Run `eval/run_eval.py` across all 6 quality gates (`Kanji Homographs == 100%`, `JA KER <= 1%` & `0%` N5-L01 keywords, `VI CER <= 3%`, `LUFS delta <= 1.0`, `Cosine Similarity > decoy baseline`, `Duration <= s.duration`). Save eval report + sample clips locally.
- [ ] **Step 7:** Launch `server/app.py` over `colab ssh --proxy-mode -s motage-tts-train`, run `motage render n5-l01-test --ratios 9:16` into `projects/n5-l01-test/out/n5-l01-test_9x16_bilingual_v2.mp4` (`0` Veo credits!), verify output audio/video telemetry, then `colab stop -s motage-tts-train` when done!
