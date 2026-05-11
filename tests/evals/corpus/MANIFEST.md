# Apollo 11 Eval Corpus Manifest

All assets are NASA-produced and in the public domain under
[17 U.S.C. § 105](https://www.copyright.gov/title17/92chap1.html#105).

Each entry includes the source URL, SHA-256, and modality. The hashes are
verified by `python -m tests.evals.scripts.fetch_corpus --verify` and act as
a byte-stability gate — reproducible eval runs depend on byte-stable inputs.

## PDFs (`pdf/`)

| Filename | Source | SHA-256 | Notes |
|---|---|---|---|
| `apollo_11_mission_report.pdf` | https://ntrs.nasa.gov/api/citations/19710015566/downloads/19710015566.pdf | _(populated by fetch_corpus.py)_ | Official NASA Apollo 11 Mission Report (NTRS 19710015566); ~12 MB |
| `apollo_11_press_kit.pdf` | https://www.hq.nasa.gov/alsj/a11/A11_PressKit.pdf | _(populated by fetch_corpus.py)_ | Pre-launch press kit (ALSJ mirror) |

## Audio (`audio/`)

| Filename | Source | SHA-256 | Notes |
|---|---|---|---|
| `apollo11_landing.mp3` | https://www.hq.nasa.gov/alsj/a11/a11.landing.mp3 | _(populated by fetch_corpus.py)_ | Final descent + lunar landing audio |
| `apollo11_one_small_step.mp3` | https://www.hq.nasa.gov/alsj/a11/a11.step.mp3 | _(populated by fetch_corpus.py)_ | Armstrong's first step on the Moon |

## Images (`images/`)

| Filename | Source | SHA-256 | Notes |
|---|---|---|---|
| `buzz_aldrin_visor_HR.jpg` | https://www.hq.nasa.gov/alsj/a11/AS11-40-5903HR.jpg | _(populated by fetch_corpus.py)_ | Iconic Buzz Aldrin visor photo (AS11-40-5903) |
| `lm_eagle_ascent_HR.jpg` | https://www.hq.nasa.gov/alsj/a11/AS11-44-6642HR.jpg | _(populated by fetch_corpus.py)_ | LM Eagle ascent stage (AS11-44-6642) |

## Transcripts (`transcripts/`)

| Filename | Source | SHA-256 | Notes |
|---|---|---|---|
| `apollo_lunar_surface_journal_index.html` | https://www.hq.nasa.gov/alsj/a11/A11_LunarSurfaceJournal.html | _(populated by fetch_corpus.py)_ | ALSJ index page |
| `apollo11_landing_transcript.html` | https://www.hq.nasa.gov/alsj/a11/a11.lndg.html | _(populated by fetch_corpus.py)_ | Annotated lunar landing voice transcript |

## Verification

```bash
python -m tests.evals.scripts.fetch_corpus            # download missing + populate SHA-256s
python -m tests.evals.scripts.fetch_corpus --verify   # verify only; hard-fail on mismatch
```

## Adding new files

1. Add a row above with the source URL and `_(populated by fetch_corpus.py)_` as the SHA-256 placeholder.
2. Run `python -m tests.evals.scripts.fetch_corpus` — it computes and prints the actual SHA-256 for any placeholder rows.
3. Manually paste the printed SHA-256 into the table, replacing the placeholder.
4. Commit MANIFEST.md alongside the new asset.
