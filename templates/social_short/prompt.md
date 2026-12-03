# social_short — shot-list guide for Antigravity

Goal: a 15–60 s vertical clip that stops the scroll in the first 2 seconds.

Structure (3–6 shots, 8 s each from Veo):
1. **Hook** — a striking visual + a question or bold claim in the voiceover.
2. **Value** (1–3 shots) — one idea per shot, visual matches the words.
3. **CTA** — `overlay: {kind: cta, text: ...}` + a short call to action.

Prompt rules (Veo 3.1 on Flow):
- Start with `Vertical 9:16` (or the project aspect), then subject → action → setting → light → camera move.
- One subject and one action per shot; 25–60 words; concrete nouns, no abstract adjectives stacks.
- Always end with `no text` (Veo garbles on-screen text; captions are added in post).
- Keep a recurring character identical by referencing a `characters:` entry and using `mode: ingredients`.
- Avoid real people's names, brands, logos, copyrighted characters.

Voiceover rules:
- ≤ 18 Vietnamese words per shot (≈ 5 s of speech); conversational, second person.
- Captions come from the voiceover automatically; use `subtitle:` only to shorten.
