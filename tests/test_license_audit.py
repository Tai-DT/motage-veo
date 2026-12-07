"""Tests for commercial-safe model/dataset license audit gate."""
from pathlib import Path

from colab_lmm.eval.license_audit import (
    DEFAULT_STACK_IDS,
    audit_manifest,
    write_audit_report,
)


def test_default_stack_passes_commercial_audit():
    ok, violations = audit_manifest(DEFAULT_STACK_IDS)
    assert ok is True
    assert violations == []


def test_forbidden_nc_assets_are_rejected():
    for bad in [
        "pnnbao-ump/VieNeu-TTS-1000h",
        "pnnbao-ump/VieNeu-TTS-140h",
        "linhtran92/viet_bud500",
        "nguyendv02/ViMD_Dataset",
        "thivux/phoaudiobook",
        "capleaf/viVoice",
        "vivos",
        "Qwen/Qwen2.5-3B-Instruct",
        "sarulab/jvs_corpus",
    ]:
        ok, violations = audit_manifest([*DEFAULT_STACK_IDS, bad])
        assert ok is False
        assert any(bad.lower() in v.lower() for v in violations)


def test_unknown_asset_is_rejected_fail_closed():
    ok, violations = audit_manifest([*DEFAULT_STACK_IDS, "some-org/unverified-dataset"])
    assert ok is False
    assert any("unverified-dataset" in v for v in violations)


def test_write_audit_report(tmp_path: Path):
    out = write_audit_report(tmp_path / "LICENSE_AUDIT.md")
    text = out.read_text(encoding="utf-8")
    assert "Apache 2.0" in text
    assert "VieNeu-TTS-1000h" in text
    assert "Qwen2.5-3B" in text
