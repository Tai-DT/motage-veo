"""Fail-closed commercial license allowlist and audit report generator."""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LicenseEntry:
    id: str
    role: str
    license: str
    commercial_ok: bool
    source_note: str


ALLOWLIST: dict[str, LicenseEntry] = {
    "Qwen/Qwen3-4B": LicenseEntry(
        id="Qwen/Qwen3-4B",
        role="Layer 1 script rewriter & duration budget LMM",
        license="Apache 2.0",
        commercial_ok=True,
        source_note="Alibaba Qwen3 dense model; Apache 2.0 commercial-safe",
    ),
    "Qwen/Qwen3-1.7B": LicenseEntry(
        id="Qwen/Qwen3-1.7B",
        role="Lightweight script rewriter fallback",
        license="Apache 2.0",
        commercial_ok=True,
        source_note="Alibaba Qwen3 dense model; Apache 2.0 commercial-safe",
    ),
    "pnnbao-ump/VieNeu-TTS": LicenseEntry(
        id="pnnbao-ump/VieNeu-TTS",
        role="Layer 2 Vietnamese specialist TTS repo",
        license="Apache 2.0",
        commercial_ok=True,
        source_note="Phạm Nguyễn Ngọc Bảo VieNeu-TTS base model (Apache 2.0)",
    ),
    "pnnbao-ump/VieNeu-TTS-v3-Turbo": LicenseEntry(
        id="pnnbao-ump/VieNeu-TTS-v3-Turbo",
        role="Layer 2 Vietnamese specialist v3-Turbo model & presets (Ngọc Huyền)",
        license="Apache 2.0",
        commercial_ok=True,
        source_note="Public ungated Apache 2.0 model weights and built-in studio presets",
    ),
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base": LicenseEntry(
        id="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        role="Layer 2 Japanese specialist TTS backbone (SFT/LoRA)",
        license="Apache 2.0",
        commercial_ok=True,
        source_note="Alibaba Qwen3-TTS base model; Apache 2.0 commercial-safe",
    ),
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign": LicenseEntry(
        id="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        role="Text-prompted teacher timbre generator",
        license="Apache 2.0",
        commercial_ok=True,
        source_note="Alibaba Qwen3-TTS VoiceDesign model; Apache 2.0 commercial-safe",
    ),
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice": LicenseEntry(
        id="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        role="Pre-built custom voice Japanese/multilingual TTS (Ono_Anna)",
        license="Apache 2.0",
        commercial_ok=True,
        source_note="Alibaba Qwen3-TTS CustomVoice model; Apache 2.0 commercial-safe",
    ),
    "google/fleurs": LicenseEntry(
        id="google/fleurs",
        role="Optional multilingual attribution benchmark corpus",
        license="CC-BY-4.0",
        commercial_ok=True,
        source_note="Google FLEURS public speech corpus under CC-BY-4.0",
    ),
    "doof-ferb/fpt_fosd": LicenseEntry(
        id="doof-ferb/fpt_fosd",
        role="Human-recorded 48kHz Vietnamese speech corpus (FPT Open Speech)",
        license="CC-BY-4.0",
        commercial_ok=True,
        source_note="FPT Open Speech Dataset mirror tagged CC-BY-4.0 on HF",
    ),
    "ngoctrinh1209/vietnamese-tts": LicenseEntry(
        id="ngoctrinh1209/vietnamese-tts",
        role="Natural Vietnamese storytelling speech dataset",
        license="Apache 2.0",
        commercial_ok=True,
        source_note="Public Apache 2.0 Vietnamese TTS corpus (19,962 clips)",
    ),
    "tranhieudao/vietnamese-tts": LicenseEntry(
        id="tranhieudao/vietnamese-tts",
        role="Clean Vietnamese male speech corpus (24kHz)",
        license="CC-BY-4.0",
        commercial_ok=True,
        source_note="VoxPopuli-style Vietnamese speech corpus under CC-BY-4.0",
    ),
    "coutMinh/f5tts-vietnamese-finetuned": LicenseEntry(
        id="coutMinh/f5tts-vietnamese-finetuned",
        role="Base F5-TTS Vietnamese Diffusion Transformer checkpoint",
        license="MIT",
        commercial_ok=True,
        source_note="MIT-licensed Vietnamese F5-TTS checkpoint",
    ),
    "thangquang09/wav2vec2-base-vi-accent-classification": LicenseEntry(
        id="thangquang09/wav2vec2-base-vi-accent-classification",
        role="Vietnamese 3-region accent classifier (North/Central/South)",
        license="MIT",
        commercial_ok=True,
        source_note="MIT-licensed Vietnamese accent classifier",
    ),
    "SEACrowd/bud500": LicenseEntry(
        id="SEACrowd/bud500",
        role="Supplementary Vietnamese phonetic coverage",
        license="Apache 2.0",
        commercial_ok=True,
        source_note="SEACrowd VietBud500 mirror tagged Apache 2.0",
    ),
    "Qwen/Qwen3-TTS-Tokenizer-12Hz": LicenseEntry(
        id="Qwen/Qwen3-TTS-Tokenizer-12Hz",
        role="12Hz discrete multi-codebook audio tokenizer",
        license="Apache 2.0",
        commercial_ok=True,
        source_note="Official Qwen3-TTS tokenizer under Apache 2.0",
    ),
    "hexgrad/Kokoro-82M": LicenseEntry(
        id="hexgrad/Kokoro-82M",
        role="Japanese reference synthesis benchmark",
        license="Apache 2.0",
        commercial_ok=True,
        source_note="Kokoro-82M weights & permissive training stack under Apache 2.0",
    ),
    "mozilla-foundation/common_voice_16_1": LicenseEntry(
        id="mozilla-foundation/common_voice_16_1",
        role="Japanese & Vietnamese open speech sentences",
        license="CC0 1.0",
        commercial_ok=True,
        source_note="Public Domain dedication (CC0 1.0)",
    ),
    "mozilla-foundation/common_voice_17_0": LicenseEntry(
        id="mozilla-foundation/common_voice_17_0",
        role="Japanese & Vietnamese open speech sentences",
        license="CC0 1.0",
        commercial_ok=True,
        source_note="Public Domain dedication (CC0 1.0)",
    ),
    "kotoba-tech/kotoba-whisper-v2.0": LicenseEntry(
        id="kotoba-tech/kotoba-whisper-v2.0",
        role="Layer 3 Japanese ASR pronunciation gate",
        license="Apache 2.0",
        commercial_ok=True,
        source_note="Kotoba Japanese Whisper v2.0 under Apache 2.0",
    ),
    "openai/whisper-large-v3-turbo": LicenseEntry(
        id="openai/whisper-large-v3-turbo",
        role="Layer 3 Vietnamese ASR diacritic/CER gate",
        license="MIT",
        commercial_ok=True,
        source_note="OpenAI Whisper large-v3-turbo under MIT license",
    ),
    "vinai/PhoWhisper-medium": LicenseEntry(
        id="vinai/PhoWhisper-medium",
        role="Optional Layer 3 Vietnamese ASR verification cross-check",
        license="BSD-3-Clause",
        commercial_ok=True,
        source_note="VinAI PhoWhisper under BSD-3-Clause",
    ),
}

FORBIDDEN_SUBSTRINGS: tuple[tuple[str, str], ...] = (
    ("vieneu-tts-1000h", "CC-BY-NC-4.0 gated non-commercial"),
    ("vieneu-tts-140h", "CC-BY-NC-4.0 gated non-commercial"),
    ("viet_bud500", "CC-BY-NC-SA-4.0 non-commercial"),
    ("vimd_dataset", "CC-BY-NC-ND-4.0 non-commercial"),
    ("phoaudiobook", "Gated research-only / non-commercial"),
    ("vivoice", "CC-BY-NC-SA-4.0 gated non-commercial"),
    ("vivos", "CC BY-NC-SA 4.0 non-commercial"),
    ("vlsp", "Restricted VLSP research terms"),
    ("jvs", "Saruwatari Lab JVS audio restricts direct commercial use"),
    ("jsut", "Non-commercial research audio restrictions"),
    ("f5-tts-vi", "CC-BY-NC-SA-4.0 non-commercial checkpoint"),
    ("qwen2.5-3b", "Qwen Research License (non-Apache-2.0)"),
    ("qwen2.5-72b", "Qwen Research License (non-Apache-2.0)"),
    ("voicevox", "Unverified NOASSERTION / character license restrictions"),
)

DEFAULT_STACK_IDS: list[str] = [
    "Qwen/Qwen3-4B",
    "pnnbao-ump/VieNeu-TTS",
    "pnnbao-ump/VieNeu-TTS-v3-Turbo",
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "Qwen/Qwen3-TTS-Tokenizer-12Hz",
    "hexgrad/Kokoro-82M",
    "google/fleurs",
    "kotoba-tech/kotoba-whisper-v2.0",
    "openai/whisper-large-v3-turbo",
]


def audit_manifest(entries: list[str]) -> tuple[bool, list[str]]:
    """Validate that every asset ID is commercial-safe and explicitly allowlisted."""
    violations: list[str] = []
    for raw_id in entries:
        lower = raw_id.strip().lower()
        blocked = [reason for needle, reason in FORBIDDEN_SUBSTRINGS if needle in lower]
        if blocked:
            violations.append(f"{raw_id}: FORBIDDEN ({'; '.join(blocked)})")
            continue
        entry = ALLOWLIST.get(raw_id)
        if entry is None:
            violations.append(f"{raw_id}: UNKNOWN / NOT ALLOWLISTED for commercial use")
        elif not entry.commercial_ok:
            violations.append(f"{raw_id}: NOT COMMERCIAL SAFE ({entry.license})")
    return len(violations) == 0, violations


def write_audit_report(out_path: Path, entries: list[str] | None = None) -> Path:
    """Audit selected IDs and write a Markdown compliance report."""
    selected = entries or DEFAULT_STACK_IDS
    ok, violations = audit_manifest(selected)
    lines = [
        "# Commercial License Audit Report (`colab_lmm`)",
        "",
        f"**Status:** {'PASS (100% commercial-safe)' if ok else 'FAIL'}",
        "",
        "## Allowlisted Assets Used",
        "",
        "| ID | Role | License | Commercial OK | Notes |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for item_id in selected:
        entry = ALLOWLIST.get(item_id)
        if entry:
            lines.append(
                f"| `{entry.id}` | {entry.role} | `{entry.license}` | "
                f"{'Yes' if entry.commercial_ok else 'NO'} | {entry.source_note} |"
            )
    lines.extend([
        "",
        "## Explicitly Excluded Non-Commercial / Restricted Assets",
        "",
        "- `pnnbao-ump/VieNeu-TTS-1000h` (`CC-BY-NC-4.0` gated)",
        "- `thivux/phoaudiobook` (Gated research-only)",
        "- `capleaf/viVoice` (`CC-BY-NC-SA-4.0` gated)",
        "- `VIVOS` (`CC BY-NC-SA 4.0`) and `VLSP` benchmarks (restricted research)",
        "- `JVS` audio (Saruwatari Lab restricts direct commercial use) & `JSUT` (`NC`)",
        "- `F5-TTS-VI` (`CC-BY-NC-SA-4.0`)",
        "- `Qwen/Qwen2.5-3B-Instruct` (`Qwen Research License`)",
    ])
    if violations:
        lines.extend(["", "## Violations Detected", ""])
        lines.extend(f"- {v}" for v in violations)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not ok:
        raise ValueError(f"License audit failed with {len(violations)} violation(s): {violations}")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify commercial-safe model & dataset allowlist.")
    parser.add_argument("--out", type=Path, default=Path("colab_lmm/LICENSE_AUDIT.md"))
    parser.add_argument("--extra", action="append", default=[], help="Additional HF asset IDs to check")
    args = parser.parse_args(argv)
    try:
        out = write_audit_report(args.out, [*DEFAULT_STACK_IDS, *args.extra])
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"OK: license audit written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
