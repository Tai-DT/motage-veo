# story — shot-list guide for Antigravity

1. Write a 3-act outline (setup → conflict → resolution) for the requested length (8 s per shot).
2. Define every recurring character/prop in `characters:` with a precise, reusable description
   (age, hair, clothing colours, one distinctive item). Run `motage refs <id>` to create sheets.
3. Shots with a character: `mode: ingredients`, `refs: [<character id>]`, and repeat the key visual
   traits in the prompt.
4. Continuous action across consecutive shots: `mode: frames`, `chain_from: <previous shot>` — the
   previous selected take's last frame becomes this shot's first frame. Chained shots run only after
   the previous shot is selected, so run → review → run again.
5. Prompt shape: `<aspect> <shot size>, <subject> <action>, <setting>, <light>, <camera move>, no text`.
6. Voiceover: narration ≤ 18 words per shot; dialogue goes in quotes inside the Veo prompt only if
   lip-sync matters (Veo generates native speech), otherwise keep it in `voiceover`.
