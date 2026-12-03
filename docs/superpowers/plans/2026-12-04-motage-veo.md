# motage-veo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the `motage` CLI that turns a `project.yaml` shot list into finished multi-ratio videos, generating clips on Google Flow through a Playwright-driven browser and post-producing with ffmpeg.

**Architecture:** File-based project state (`projects/<id>/project.yaml` + `log.jsonl`) drives a resumable queue. A Playwright Flow driver reads every locator from `flow_selectors.yaml` and raises typed errors (`UiDrift`, `HardStop`) mapped to exit codes Antigravity reacts to. Render is a pure ffmpeg pipeline fed by edge-tts audio and generated ASS subtitles.

**Tech Stack:** Python ≥3.11 (uv), typer, pydantic v2, PyYAML, playwright (Chrome channel), edge-tts, ffmpeg/ffprobe, pytest.

**Spec:** `docs/superpowers/specs/2026-12-04-motage-veo-design.md`

## Global Constraints
- No paid API calls; Flow only through the browser UI.
- HardStop (CAPTCHA / verify-human / sign-in page / quota banner) halts the whole queue, exit code 4, never retried or bypassed.
- Exit codes: 0 ok, 2 validation error, 3 UI_DRIFT, 4 HARD_STOP, 5 budget exceeded.
- All Flow locators live in `flow_selectors.yaml`; none hardcoded in Python.
- Chrome profile dir: `~/.motage/chrome-profile`; passwords never stored.
- Draft model `veo-3.1-fast`, 2 takes per submission, select threshold 7/10, max 2 retries then `needs_human`.
- Shot states: `planned|submitted|generated|selected|rendered|needs_human`.
- Every command supports `--json`.

## Review Focus
1. Resuming a project whose shot is `submitted` but not downloaded → must re-download by recorded clip id/project URL, not resubmit (test in Task 5).
2. Voiceover longer than the clip → shot is extended (freeze tail), not truncated audio (test in Task 3).
3. Japanese text with kanji + furigana and Vietnamese diacritics render without tofu → ASS uses a bundled/explicit CJK+VI font (test in Task 3 asserts font name in ASS header).
4. Budget exactly reached → next submission refused with exit 5 (test in Task 2).
5. Missing ref image referenced by a shot → `validate` exits 2 naming the file (test in Task 1).

---

### Task 1: Scaffold, schema, project store, basic CLI
**Files:** Create `pyproject.toml`, `motage/{__init__,cli,schema,project}.py`, `tests/test_project.py`
**Interfaces — Produces:**
- `schema.Project`, `schema.Shot`, `schema.Take`, `schema.Character` (pydantic) matching spec §4.
- `project.load(pid: str, root: Path = PROJECTS) -> Project`; `project.save(p: Project)`; `project.transition(p, shot_id, to: str, detail: str = "")` (validates allowed transitions, appends `log.jsonl`).
- CLI: `motage new <template> --id --title`, `motage validate <id>`, `motage status <id>`.
- [ ] Test: `transition` planned→submitted ok; planned→selected raises `ValueError`; log line written.
- [ ] Test: validate on shot with missing ref file → exit 2, message contains filename.
- [ ] Implement, run `uv run pytest -q`, commit.

### Task 2: Credit guard
**Files:** Create `motage/credits.py`, `costs.yaml`, `tests/test_credits.py`
**Interfaces — Produces:** `credits.estimate(p: Project) -> int`; `credits.check(p: Project, cost: int) -> None` raises `BudgetExceeded`; `credits.cost_of(model: str, mode: str, takes: int) -> int`.
- [ ] Test: used=280, budget=300, next=20 → allowed; used=300, next=20 → `BudgetExceeded`.
- [ ] Implement, test, commit.

### Task 3: Render pipeline
**Files:** Create `motage/render/{__init__,tts,subtitles,compose,reframe}.py`, `tests/test_render.py`
**Interfaces — Produces:**
- `tts.synth(text: str, lang: str, out: Path) -> tuple[Path, float]` (edge-tts; voices vi-VN-HoaiMyNeural, ja-JP-NanamiNeural).
- `subtitles.build_ass(cues: list[Cue], style: str, size: tuple[int,int]) -> str`; `Cue(start, end, text, ruby: str|None)`.
- `compose.render_project(p: Project) -> list[Path]` writes `out/<id>_<ratio>.mp4`.
- `reframe.ratio_size(ratio: str) -> tuple[int,int]` (9:16→1080x1920, 16:9→1920x1080, 1:1→1080x1080).
- [ ] Test: synthetic 3 s testsrc clip + 5 s voiceover → shot output ≥5 s.
- [ ] Test: ASS header contains font with CJK+VI coverage and ruby line for furigana cue.
- [ ] Test: render two ratios → both files exist with correct WxH via ffprobe.
- [ ] Implement, test, commit.

### Task 4: Templates + Antigravity skill
**Files:** Create `templates/{social_short,jp_vocab,story,product_ad}/{template.yaml,prompt.md}`, `.agents/skills/motage/SKILL.md`, `assets/{music,brand}/README.md`
- [ ] `motage new <each template>` produces a valid project (`validate` exit 0 ignoring refs). Commit.

### Task 5: Flow driver, queue, review commands
**Files:** Create `motage/flow/{__init__,driver,selectors,errors}.py`, `flow_selectors.yaml`, `motage/{queue,review}.py`, `tests/fake_flow/index.html`, `tests/test_driver.py`
**Interfaces — Produces:**
- `errors.UiDrift(step, key, debug_dir)`, `errors.HardStop(reason)`, `errors.FlowTimeout`.
- `driver.FlowDriver(profile_dir, selectors, base_url)` with `open_project`, `submit(shot, model, aspect, takes) -> list[str]`, `wait_done(ids, timeout)`, `download(id, dest) -> Path`, `generate_image(prompt, dest)`.
- `queue.run(p, driver, shots=None, final=False)`; CLI `login`, `run`, `frames`, `select`, `retry`, `refs`.
- [ ] Test (fake Flow page): submit → download produces file; shot moves to `generated`.
- [ ] Test: fake page with captcha element → `HardStop`, exit 4, queue stops.
- [ ] Test: renamed button → `UiDrift` with debug_dir containing screenshot.
- [ ] Test: shot `submitted` with recorded clip ids → resume downloads, does not resubmit.
- [ ] Implement, test, commit.

### Task 6: Live Flow calibration + smoke video
- [ ] `motage login` → user signs in manually.
- [ ] Capture real Flow labels into `flow_selectors.yaml` via headed Playwright inspection.
- [ ] `motage run smoke` (1–2 shots, Fast, social_short) → frames → select → render → `out/` video. Commit selectors.
