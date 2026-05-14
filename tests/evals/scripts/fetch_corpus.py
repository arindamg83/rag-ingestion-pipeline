"""Fetches the example corpus assets defined in MANIFEST.md and verifies SHA-256.

This repo ships an Apollo 11 example corpus — see MANIFEST.md for the source
URLs and expected hashes. The fetcher is corpus-agnostic: rewrite MANIFEST.md
to point at your own URLs + hashes and this script will pull and verify them
the same way.

Run modes:
  python -m tests.evals.scripts.fetch_corpus            # download missing + verify all
  python -m tests.evals.scripts.fetch_corpus --verify   # verify only, no download
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

CORPUS_ROOT = Path(__file__).parent.parent / "corpus"
MANIFEST_PATH = CORPUS_ROOT / "MANIFEST.md"
PLACEHOLDER_RE = re.compile(r"_\(populated[^)]*\)_")

# Some NASA hosts (notably ntrs.nasa.gov) reject any UA containing the
# substring "Python-urllib" with HTTP 403, regardless of the rest of the
# string. Identify ourselves with a descriptive UA so the request is accepted
# and the fetch is auditable in server logs.
_USER_AGENT = "rag-ingestion-pipeline-eval/1.0 (+https://github.com/)"

# Maps section header markers (e.g., "## PDFs (`pdf/`)") to subdirectories
_SECTION_RE = re.compile(r"^##\s+\w+\s+\(`([^`]+)`\)")
_ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*(\S+)\s*\|\s*([^|]+?)\s*\|")

# Content-Type sanity per modality. We accept any header whose lowercased
# value starts with one of these prefixes. This catches the failure mode
# where a server returns HTTP 200 with an HTML "asset moved" landing page
# for a missing binary asset — which would otherwise pass through silently
# and pollute the corpus with byte-stable garbage.
_CONTENT_TYPE_PREFIXES: dict[str, tuple[str, ...]] = {
    "pdf": ("application/pdf",),
    "audio": ("audio/",),
    "images": ("image/",),
    "transcripts": ("text/html", "text/plain"),
}


class ContentTypeMismatch(RuntimeError):
    """Raised when a downloaded resource's Content-Type doesn't match its modality."""


@dataclass(frozen=True)
class ManifestEntry:
    filename: str
    source_url: str
    sha256: str | None  # None for placeholder
    modality: str       # e.g., "pdf", "audio", "images", "transcripts"


def parse_manifest(path: Path) -> list[ManifestEntry]:
    entries: list[ManifestEntry] = []
    current_modality: str | None = None
    for line in path.read_text().splitlines():
        section = _SECTION_RE.match(line)
        if section:
            current_modality = section.group(1).strip("/")
            continue
        row = _ROW_RE.match(line)
        if row and current_modality:
            filename, url, sha_text = row.group(1), row.group(2), row.group(3).strip()
            sha = None if PLACEHOLDER_RE.search(sha_text) else sha_text
            entries.append(ManifestEntry(filename, url, sha, current_modality))
    return entries


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _content_type_ok(content_type: str | None, modality: str) -> bool:
    """Return True iff the Content-Type header is acceptable for this modality."""
    if not content_type:
        return False
    head = content_type.split(";", 1)[0].strip().lower()
    prefixes = _CONTENT_TYPE_PREFIXES.get(modality, ())
    return any(head.startswith(p) for p in prefixes)


def download(url: str, dest: Path, modality: str) -> None:
    """Download `url` to `dest` and validate Content-Type against `modality`.

    On Content-Type mismatch, the partially-written file is removed and
    `ContentTypeMismatch` is raised so a retry actually retries instead of
    finding a stale bogus file.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  fetching: {url}", file=sys.stderr)
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req) as r:
        content_type = r.headers.get("Content-Type")
        if not _content_type_ok(content_type, modality):
            # Drain and discard so the connection closes cleanly; nothing is
            # written to disk in this branch.
            raise ContentTypeMismatch(
                f"unexpected Content-Type for {dest.name} "
                f"(modality={modality}): got {content_type!r}; "
                f"expected prefix in {_CONTENT_TYPE_PREFIXES.get(modality, ())}"
            )
        with dest.open("wb") as f:
            while True:
                chunk = r.read(65536)
                if not chunk:
                    break
                f.write(chunk)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="skip downloads, verify only")
    args = parser.parse_args(argv)

    entries = parse_manifest(MANIFEST_PATH)
    failures: list[str] = []

    for entry in entries:
        dest = CORPUS_ROOT / entry.modality / entry.filename
        if not dest.exists():
            if args.verify:
                failures.append(f"missing: {dest}")
                continue
            try:
                download(entry.source_url, dest, entry.modality)
            except ContentTypeMismatch as exc:
                # Make sure no partial / bogus file is left so a retry retries.
                if dest.exists():
                    dest.unlink()
                failures.append(str(exc))
                continue
        actual = sha256_of_file(dest)
        if entry.sha256 is None:
            print(f"  computed sha256 for {entry.filename}: {actual}", file=sys.stderr)
            print("  update MANIFEST.md to record this hash, then re-run", file=sys.stderr)
        elif actual != entry.sha256:
            failures.append(
                f"SHA-256 mismatch: {entry.filename} expected {entry.sha256} got {actual}"
            )

    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    print(f"OK: {len(entries)} entries verified", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
