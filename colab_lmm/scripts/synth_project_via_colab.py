"""Build exact cache-keyed TTS manifest for a motage project and run batch synthesis."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from motage.project import load as load_project
from motage.render import tts
from motage.render.spoken import ShotContext


def build_project_tts_manifest(project_id: str, projects_root: Path | None = None) -> list[dict[str, Any]]:
    """Build manifest items with cache filenames matching compose.shot_segment + tts._synth_colab."""
    proj = load_project(project_id, root=projects_root)
    items: list[dict[str, Any]] = []
    for shot in proj.shots:
        if shot.selected is None or not shot.takes or not shot.takes[shot.selected].file:
            continue
        ov = shot.overlay
        ctx = ShotContext(
            shot_id=shot.id,
            target_duration_sec=shot.duration or 8.0,
            word=ov.word if ov else None,
            reading=ov.reading if ov else None,
            meaning=ov.meaning if ov else None,
            voiceover=shot.voiceover,
        )
        for lang in proj.language.voice:
            text = shot.voiceover.get(lang)
            if not text:
                continue
            key = tts._colab_cache_key(lang, "+0%", text, ctx)
            items.append(
                {
                    "filename": f"colab_{lang}_{key}.wav",
                    "shot_id": shot.id,
                    "lang": lang,
                    "rate": "+0%",
                    "text": text,
                    "context": ctx.model_dump(mode="json"),
                }
            )
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build project TTS manifest for Colab batch synthesis")
    parser.add_argument("project_id", help="Project ID under projects/")
    parser.add_argument("--projects-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True, help="Output manifest JSON path")
    args = parser.parse_args(argv)

    items = build_project_tts_manifest(args.project_id, projects_root=args.projects_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"OK: wrote {len(items)} TTS manifest items -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
