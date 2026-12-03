# motage-veo — Design Spec

**Date:** 2026-12-04 · **Status:** Draft for review · **Owner:** Tai

## 1. Goal

A local "video factory" driven from Antigravity chat. A natural-language command
(e.g. "làm 5 video từ vựng N3 bài 2") produces finished, captioned, voiced videos
whose clips are generated on **Google Flow** (flow.google.com) using the user's
Google AI Pro/Ultra subscription — **no paid API calls**.

### Success criteria
1. One chat command → `projects/<id>/out/*.mp4` in all requested aspect ratios, without manual steps in the happy path.
2. Characters/products stay visually consistent across shots of one project.
3. A run interrupted at any point resumes with `motage run <id>` without duplicate Flow submissions.
4. When Flow's UI changes, the failure is reported as `UI_DRIFT` with evidence, and fixing `flow_selectors.yaml` is enough to resume.
5. Credit spend never exceeds the project's `credit_budget`.

### Non-goals (v1)
Web dashboard, VOICEVOX, auto-publishing to social platforms, paid Veo/Gemini API.

### Constraints & risk (accepted by user)
- Flow has no public API; automation drives the web UI. This may conflict with Google Labs terms and can trigger account limits. Mitigations: rate limiting, credit budget, human-like pacing.
- **Hard stop rule:** on CAPTCHA, "verify you are human", sign-out, or quota/abuse notices the whole queue halts and the user is notified. The system never retries, waits out, or bypasses these.
- Passwords are never stored; the user logs in manually once in a dedicated Chrome profile.

## 2. Video types (templates)

| Template | Typical output | Specifics |
|---|---|---|
| `social_short` | 15–60 s, 9:16, many per batch | Hook in first 2 s, punchy captions, music-forward |
| `jp_vocab` | 30–60 s per word set, 9:16 | Word card overlays, JA + furigana + VI meaning, JA TTS then VI TTS, data from Noryokudo export (CSV/JSON) |
| `story` | 1–3 min, 16:9 or 9:16 | Character sheets, ingredients mode, last-frame chaining between consecutive shots |
| `product_ad` | 15–30 s, multi-ratio | Product reference images, CTA end card, brand outro |

Each template = `templates/<name>/template.yaml` (structure, shot count range,
prompt style guide, caption style, music tags, default ratios) + `prompt.md`
(instructions Antigravity follows to write the shot list).

## 3. Architecture

```mermaid
flowchart LR
  U["Chat command"] --> P["Planner (Antigravity + template)"]
  P --> Y["project.yaml (shot list)"]
  Y --> R["Ref assets (Flow image gen)"]
  R --> Q["Queue + credit budget"]
  Q --> F["Flow driver (Playwright)"]
  F -->|UI_DRIFT| H["Self-heal (Antigravity + DevTools)"]
  H --> F
  F -->|HARD_STOP| X["Halt + notify user"]
  F --> D["shots/<shot>/take_N.mp4"]
  D --> S["Auto-review (frames → Antigravity score)"]
  S -->|fail ≤2x| Q
  S --> PP["Render (ffmpeg, TTS, ASS subs, music, brand)"]
  PP --> O["out/<id>_9x16.mp4 …"]
```

### Repository layout
```
motage-veo/
  pyproject.toml            # uv project, entry point `motage`
  motage/
    cli.py                  # typer commands
    schema.py               # pydantic models for project.yaml
    project.py              # load/save, state transitions, log.jsonl
    credits.py              # cost table + budget guard
    queue.py                # resumable job runner, concurrency, pacing
    flow/
      driver.py             # Playwright actions
      selectors.py          # loads flow_selectors.yaml
      errors.py             # UiDrift, HardStop, FlowTimeout
    review.py               # frame extraction + score file handling
    render/
      tts.py                # edge-tts wrapper, returns audio + word timings
      subtitles.py          # ASS generation incl. furigana ruby
      compose.py            # ffmpeg concat, xfade, ducking, overlays
      reframe.py            # multi-ratio export (crop / blur-pad)
    data/noryokudo.py       # vocab loader for jp_vocab
  flow_selectors.yaml
  templates/{social_short,jp_vocab,story,product_ad}/
  assets/{music,brand,fonts}/
  projects/<id>/            # runtime data (gitignored)
  tests/
  .agents/skills/motage/SKILL.md
```

## 4. Data model (`projects/<id>/project.yaml`)

```yaml
id: n3-l2-001
template: jp_vocab
title: "N3 Bài 2 – Từ vựng công việc"
aspect: "9:16"
export_ratios: ["9:16", "1:1"]
language: { voice: [ja, vi], subtitles: [ja, vi], furigana: true }
credit_budget: 300
models: { draft: veo-3.1-fast, final: veo-3.1-quality }
characters:
  - id: teacher
    description: "young Japanese woman, navy blazer, short bob, warm smile"
    refs: [refs/teacher_sheet.png]
shots:
  - id: s01
    mode: ingredients        # text | frames | ingredients
    refs: [teacher]
    prompt: "…"
    duration: 8
    voiceover: { ja: "会議（かいぎ）", vi: "Cuộc họp" }
    overlay: { kind: word_card, word: 会議, reading: かいぎ, meaning: "cuộc họp" }
    chain_from: null         # shot id whose last frame becomes first frame
    state: planned           # planned|submitted|generated|selected|rendered|needs_human
    takes: []                # [{file, flow_clip_id, score, notes}]
    attempts: 0
```

Every state change is appended to `log.jsonl` (`ts, shot, from, to, detail`).
Flow submissions record the Flow project URL and clip ids so a resumed run
re-downloads instead of re-submitting.

## 5. Components

### 5.1 CLI (`motage`)
| Command | Purpose |
|---|---|
| `login` | Open dedicated Chrome profile at flow.google.com for manual sign-in |
| `new <template> --id --title` | Scaffold project folder + skeleton `project.yaml` |
| `validate <id>` | Schema + credit estimate + missing refs |
| `refs <id>` | Generate character/product sheets in Flow image mode |
| `run <id> [--shots s01,s02] [--final]` | Submit → wait → download takes; resumable |
| `frames <id>` | Extract 4 frames/take to `shots/<shot>/frames/` for review |
| `select <id> <shot> <take>` / `retry <id> <shot> --prompt` | Apply review decisions |
| `render <id>` | Full post-production → `out/` |
| `status <id>` | Table of shot states + credits used |

All commands print machine-readable JSON with `--json` so Antigravity can parse results.

### 5.2 Flow driver
- Playwright `launch_persistent_context` on `~/.motage/chrome-profile` using installed Chrome (`channel="chrome"`), headed.
- Primitives: `open_project(name)`, `upload_ref(path)`, `submit(prompt, mode, model, aspect, count, refs, first_frame)`, `wait_done(job, timeout)`, `download(clip, dest)`, `generate_image(prompt, refs)`.
- **All selectors live in `flow_selectors.yaml`** (role/text-based locators preferred over CSS). Code never hardcodes UI strings.
- Pacing: `max_concurrent` (default 2), randomized 1.5–4 s between UI actions, cooldown between submissions.
- Hard-stop detectors (selectors + URL patterns) run before and after every action: CAPTCHA/verification, sign-in page, quota/limit banner → raise `HardStop`.
- On locator timeout: save screenshot + `page.content()` + accessibility snapshot to `projects/<id>/debug/<ts>/`, raise `UiDrift(step, selector_key, debug_dir)`.

### 5.3 Self-heal loop (Antigravity, documented in SKILL.md)
1. `motage run` exits with code 3 and JSON `{error: "UI_DRIFT", selector_key, debug_dir}`.
2. Antigravity inspects the screenshot/snapshot (or live page via chrome-devtools MCP), updates the key in `flow_selectors.yaml`.
3. Re-run `motage run <id>`; resumes at the failed shot.
Exit code 4 = `HARD_STOP` → Antigravity reports to the user and stops.

### 5.4 Credits
`credits.py` holds a cost table per model/mode (configurable in `flow_selectors.yaml`-adjacent `costs.yaml` since Flow pricing changes). `validate` and every `run` estimate remaining spend; submission refuses if `used + next > credit_budget`.

### 5.5 Auto-review
- Each submission requests **2 takes** with the draft model.
- `frames` extracts 4 evenly spaced frames per take.
- Antigravity views frames and writes scores (0–10) on: prompt adherence, character consistency, artifacts/garbled text, composition for aspect ratio.
- Best take ≥ 7 → `select`. Otherwise `retry` with a rewritten prompt; after 2 failed retries → `needs_human`.
- `--final` re-generates selected shots with the quality model (optional, budget permitting).

### 5.6 Render pipeline
1. **TTS** — `edge-tts` per voiceover line (vi-VN-HoaiMyNeural / NamMinhNeural, ja-JP-NanamiNeural / KeitaNeural), capturing word-boundary timings.
2. **Timing** — shot length = max(clip, voiceover + padding); clip is trimmed or slowed/frozen-tail to fit.
3. **Compose** — normalize clips (fps, resolution, SAR), concat with xfade.
4. **Audio** — Veo native audio at −18 dB, voiceover at 0 dB, music from `assets/music/<tag>/` ducked via `sidechaincompress`.
5. **Subtitles** — ASS generated from script + TTS timings; per-template styles; `jp_vocab` uses ruby-style furigana (reading line above kanji) and word cards.
6. **Brand** — logo overlay + outro clip from `assets/brand/`.
7. **Reframe** — primary ratio rendered natively; other ratios via center/subject crop or blur-pad.

## 6. Error handling
| Error | Behavior |
|---|---|
| `UiDrift` | Save evidence, exit 3, self-heal loop |
| `HardStop` | Halt whole queue, exit 4, notify user, no retry |
| `FlowTimeout` (generation > 6 min) | Mark take failed, retry once, then `needs_human` |
| Budget exceeded | Refuse submission, exit 5 |
| ffmpeg failure | Keep intermediates in `projects/<id>/tmp/`, show command + stderr |

## 7. Testing
- **Unit:** schema validation, state transitions, credit guard, subtitle/ASS generation (incl. furigana), ffmpeg command builders.
- **Render integration:** synthetic clips from `ffmpeg -f lavfi testsrc` + generated TTS → assert output duration, streams, resolution per ratio.
- **Driver integration:** a local fake Flow HTML page (`tests/fake_flow/`) served on localhost implementing the same roles/labels; tests submit/wait/download and UI-drift/hard-stop detection.
- **Live smoke (manual, opt-in):** `motage run smoke --shots s01` with 1 shot, Fast model, 1 take.

## 8. Open items to confirm during implementation
- Exact Flow UI labels/flows on flow.google.com (captured during the first live session into `flow_selectors.yaml`).
- Current Flow credit costs per model (filled into `costs.yaml`).
- Noryokudo export format path from the earlier session.
