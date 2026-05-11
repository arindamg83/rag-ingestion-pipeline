"""Unit tests for tests.evals.scripts.fetch_corpus (no network)."""
from __future__ import annotations

from pathlib import Path

from tests.evals.scripts.fetch_corpus import ManifestEntry, parse_manifest


def test_parse_manifest_extracts_entries(tmp_path: Path):
    manifest = tmp_path / "MANIFEST.md"
    manifest.write_text(
        """# header
## PDFs (`pdf/`)
| Filename | Source | SHA-256 | Notes |
|---|---|---|---|
| `report.pdf` | https://example.com/r.pdf | abc123 | Test |
"""
    )
    entries = parse_manifest(manifest)
    assert len(entries) == 1
    assert entries[0] == ManifestEntry(
        filename="report.pdf",
        source_url="https://example.com/r.pdf",
        sha256="abc123",
        modality="pdf",
    )


def test_parse_manifest_skips_placeholder_sha256(tmp_path: Path):
    manifest = tmp_path / "MANIFEST.md"
    manifest.write_text(
        """## PDFs (`pdf/`)
| Filename | Source | SHA-256 | Notes |
|---|---|---|---|
| `report.pdf` | https://example.com/r.pdf | _(populated by fetch_corpus.py)_ | Test |
"""
    )
    entries = parse_manifest(manifest)
    assert entries[0].sha256 is None  # placeholder treated as None


def test_parse_manifest_handles_real_apollo_manifest():
    real = Path(__file__).parent / "evals" / "corpus" / "MANIFEST.md"
    entries = parse_manifest(real)
    # 6 entries across 4 modalities (1 PDF + 1 audio + 2 images + 2 transcripts)
    assert len(entries) == 6
    modalities = {e.modality for e in entries}
    assert modalities == {"pdf", "audio", "images", "transcripts"}
