# Apollo 11 Eval Corpus Manifest

All assets are NASA-produced and in the public domain under
[17 U.S.C. § 105](https://www.copyright.gov/title17/92chap1.html#105), or hosted
on the Internet Archive (Apollo 11 audio collection — NASA public-domain mirror).

Each entry includes the source URL, SHA-256, and modality. The hashes are
verified by `python -m tests.evals.scripts.fetch_corpus --verify` and act as
a byte-stability gate — reproducible eval runs depend on byte-stable inputs.

## PDFs (`pdf/`)

| Filename | Source | SHA-256 | Notes |
|---|---|---|---|
| `apollo_11_mission_report.pdf` | https://ntrs.nasa.gov/api/citations/19710015566/downloads/19710015566.pdf | 8b7192503c5b74dc1bc9686b6bd84560f6bbbf14fa851449ddd8ddaad6137d5d | Official NASA Apollo 11 Mission Report (NTRS 19710015566); ~12 MB |

## Audio (`audio/`)

| Filename | Source | SHA-256 | Notes |
|---|---|---|---|
| `apollo11_highlights.mp3` | https://archive.org/download/Apollo11AudioHighlights/Apollo11Highlights.mp3 | 69489d726f2b110c9e7a28f677daaa8760989f0461684f0ac0c0b95cd6ea305b | NASA-curated highlight reel (17 segments: landing, "one small step", "Eagle has landed"); ~87 MB |

## Images (`images/`)

| Filename | Source | SHA-256 | Notes |
|---|---|---|---|
| `buzz_aldrin_visor.jpg` | https://images-assets.nasa.gov/image/as11-40-5903/as11-40-5903~medium.jpg | 24bf4ce093822101801f5ba3cad3f84525a5c6a42927b0a29579581c13c691ce | Iconic Buzz Aldrin visor photo (AS11-40-5903); ~262 KB medium-res |
| `lm_eagle_ascent.jpg` | https://images-assets.nasa.gov/image/as11-44-6642/as11-44-6642~medium.jpg | beb1530bd933bd1f0f1bea5355479c4b2a60fe5690eccc0c64ff1632346672ca | LM Eagle ascent stage above lunar surface (AS11-44-6642); ~94 KB |

## Transcripts (`transcripts/`)

| Filename | Source | SHA-256 | Notes |
|---|---|---|---|
| `apollo11_overview.html` | https://history.nasa.gov/wp-content/uploads/static/history/alsj/a11/a11ov.html | 0e4db52d8496a0904eb14901c0eb5a52fddf6108698f938482e7aabb0d1b737a | ALSJ Apollo 11 mission overview |
| `apollo11_summary.html` | https://history.nasa.gov/wp-content/uploads/static/history/alsj/a11/a11.summary.html | 6a6ac2f9cd1b0f09ca06fe5e3613eab776fccc028249c45634b167c7f25dc7f2 | ALSJ Apollo 11 mission summary (~39 KB) |

## Verification

```bash
python -m tests.evals.scripts.fetch_corpus            # download missing + populate SHA-256s
python -m tests.evals.scripts.fetch_corpus --verify   # verify only; hard-fail on mismatch
```

## Content-Type sanity

`fetch_corpus.py` validates downloaded payload against the expected modality:

| Modality | Expected `Content-Type` prefix |
|---|---|
| `pdf` | `application/pdf` |
| `audio` | `audio/` |
| `images` | `image/` |
| `transcripts` | `text/html` or `text/plain` |

If the server returns the wrong content type for a manifest entry, the fetcher
hard-fails — this is a regression check for stale URLs (e.g., NASA's redirect
landing page that serves HTML for missing assets at HTTP 200).

## Adding new files

1. Add a row above with the source URL and `_(populated by fetch_corpus.py)_` as the SHA-256 placeholder.
2. Run `python -m tests.evals.scripts.fetch_corpus` — it computes and prints the actual SHA-256 for any placeholder rows.
3. Manually paste the printed SHA-256 into the table, replacing the placeholder.
4. Commit MANIFEST.md alongside the new asset.
