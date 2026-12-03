---
name: motage
description: Make videos with Google Flow (Veo) from a chat request — social shorts, Japanese vocabulary videos, short stories with consistent characters, product ads. Use when the user asks to "làm video", create shorts/reels, vocab videos, or run/resume/render a motage project in this repo.
---

# motage — Antigravity × Google Flow video factory

Repo root: this workspace. CLI: `uv run motage <cmd> ... --json` (always pass `--json` and parse it).
Spec: `docs/superpowers/specs/2026-12-04-motage-veo-design.md`.

## Pipeline
1. **Plan** — pick a template (`social_short`, `jp_vocab`, `story`, `product_ad`).
   `uv run motage new <template> --id <slug> --title "<title>" --json`
   Read `templates/<template>/prompt.md`, then rewrite `projects/<id>/project.yaml` `shots:` (and
   `characters:`) following it. Keep `state: planned` for new shots.
2. **Validate** — `uv run motage validate <id> --json`; fix every error; respect `credit_budget`.
3. **Refs** (story/ad with characters lacking refs) — `uv run motage refs <id> --json`.
4. **Generate** — `uv run motage run <id> --json` (run in background; generation takes minutes).
5. **Review** — `uv run motage frames <id> --json`, open every frame image with `read_file`, score
   each take 0–10 = mean of: prompt adherence, character/product consistency, no artifacts or
   garbled text, composition fits the aspect. Then
   `uv run motage score <id> <shot> --scores a,b [--prompt "<rewritten prompt>"] --json`.
   Score ≥ 7 selects; otherwise give a rewritten prompt that fixes the observed problem, and run
   step 4 again for requeued shots. Chained shots (`chain_from`) start after their source is selected.
6. **Render** — `uv run motage render <id> --json` → `projects/<id>/out/<id>_<ratio>.mp4`.
   Open a few frames of the output to check captions before reporting.

## Exit codes — react exactly like this
| code | meaning | action |
|---|---|---|
| 2 | invalid project | fix project.yaml, re-run |
| 3 | `UI_DRIFT` | open `debug_dir` (`screenshot.png`, `aria.yaml`), find the element for `key`, update `flow_selectors.yaml` (role+name preferred), re-run the same command |
| 4 | `HARD_STOP` | **stop everything** and tell the user: CAPTCHA / verification / sign-out / quota. Never retry, wait out, or work around it. The user resolves it (`uv run motage login` to sign in again) |
| 5 | budget exceeded | ask the user before raising `credit_budget` |

## Rules
- Never put passwords or cookies in files or chat; sign-in happens only via `motage login`.
- Prompts end with `no text`; no real people, brands, or copyrighted characters.
- Default to the draft model; `--final` (quality model) only when the user asks.
- `motage run` is resumable — re-running never double-submits shots already submitted.
