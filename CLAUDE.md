# Music audio transcriber: agent brief

Audio (or video) of a performance in, NoteEvents + MIDI out; sheet music comes from the sibei-score repo
(`~/projects/sibei-score`) through the NoteEvents contract. Plan: `PLAN.md`. Build order: `SLICES.md`.
Decisions: `docs/adr/`. Decision register and licence research: `QUESTIONS.md`. Board: Pandan `MUS` (id 48).

**Trust the code over the docs where they disagree, then fix the docs.**

## Status

| Slice | State |
|---|---|
| Scaffold, CI, hooks | built |
| V1 mono eval loop | merged; real-clip eval waits on recorded clips |
| V2 voice/bass to sheet | merged; audio to PDF works through a local sibei-score (`make e2e-sibei`) |
| V3 hosted worker | merged; S3 presigned path verified (`make e2e-sibei-s3`); runbook in `docs/worker-runbook.md`; no hosted deployment yet |
| V7 separation | groundwork built (mix recipes, SDR/SI-SDR, baselines incl. render-from-notes; `mat eval --suite separation`); `mat chain` runs ingest, separate, per-stem transcribe with cached stages on dev baselines; no trained model yet |
| V4 piano | groundwork built (recipes, `mat synth corpus`, `mat eval --suite piano`, classical baseline); model waits on F5 GPU budget |
| V5-V6, V8-V10 | not started |

## Commands

```
make            # list targets
make install    # uv sync --frozen
make check      # pre-push gate: ruff, mypy --strict, unit tests (fast, no infra)
make test-integration   # needs fluidsynth (or `make docker-fluidsynth`) + `uv run mat synth fetch-soundfont`
make licenses   # fail on GPL/AGPL runtime deps
mat eval --suite piano --genre all --human 1  # genres: pop blues jazz classical rock metal (src/mat/synth/theory.py)
mat eval --suite piano --renderer sfizz  # needs `sfizz_render` on PATH (not in Ubuntu 24.04 apt: build sfztools/sfizz with only SFIZZ_RENDER on) and an SFZ piano ($MAT_SFZ_PIANO or ~/.cache/mat/sfz/salamander)
mat synth band --genre all -n 6  # band mixes (drums bass guitar keys lead) with exact stems in data/band; needs fluidsynth
mat mine drums --dir ~/.cache/mat/data/gmd/groove  # count drum-bar patterns (Groove MIDI); `mat mine midi --dir D` for multitrack MIDI (Slakh); stats go to ~/.cache/mat/stats, never the repo
mat train shards --out ~/.cache/mat/train --split train -n 2000  # sfizz clips -> .npz shards (int16 audio + onset/frame rolls); splits use disjoint seeds; ~1.4 s and 0.75 MB per clip
mat train fit --data ~/.cache/mat/train --out ~/.cache/mat/run1  # piano onsets-and-frames model; resumable; `uv sync --group train` first (`make install` removes torch)
mat eval --suite piano --renderer sfizz --genre all --human 1 --model ~/.cache/mat/run1/best.pt  # scores the model and the baseline on the held-out test-split clips (match the shard settings)
mat bom check --paid-path  # fail on an unreviewed or dev-only BOM row on the paid path (ids in bom/paid-path.toml); CI runs it
mat chain FILE --out DIR   # ingest, separate, transcribe each stem; artifacts and manifest.json in DIR
mat synth real-kit --instrument voice|bass  # MIDI parts, click tracks and guide audio (data/real) to record the real eval clips against
make e2e-sibei  # audio -> worker -> sibei-score draft -> PDF; needs SIBEI_SCORE_DIR (a sibei-score checkout)
make e2e-sibei-s3  # same, with a throwaway S3 store so the worker uses presigned URLs (needs Docker)
mat worker --healthcheck  # exit 0 if the worker loop ticked in the last 90 s
mat worker      # pull jobs from sibei-score; env MAT_API_URL (or --api-url) and MAT_WORKER_TOKEN (never argv)
make hooks      # install the pre-push hook
```

## Conventions

- Branch per slice off fresh `main`; PRs only; CI green before merge; never push to `main`.
- Every bug becomes a failing test first. Tests assert behaviour at the stage seam, not internals.
- `tests/unit` needs no external binaries (use the numpy tone renderer). `tests/integration` may use
  fluidsynth and the soundfont. Mark integration tests with `@pytest.mark.integration`.
- Synthetic clips are recipes (seeded); audio is a cache. Same recipe + seed must give identical bytes.
- Licences (ADR-0001, ADR-0004, ADR-0006): no GPL/AGPL in `src/`; no NC-trained weights in the paid path;
  every dataset, soundfont or model gets a row in `bom/sources.toml` with a source URL. Weights, audio,
  and soundfonts are never committed.
- NoteEvents is the only interface to sibei-score (ADR-0002). This repo never emits notation. The reference
  quantizer in `src/mat/eval` exists only to score; it is not the product's quantizer.
- Worker secrets: the `sbsw_` token and presigned URLs must never reach logs or argv (a test enforces it). Audio is download-once, kept only in a temp dir.
- Do not publish datasets or weights. Do not put secrets or personal details in commits.

## Layout

`src/mat/core` NoteEvents model, schema, MIDI export · `src/mat/synth` recipes, renderers, augmentation · `src/mat/pipeline` stage cache and chain ·
`src/mat/transcribe` transcribers · `src/mat/eval` metrics and suites · `src/mat/cli.py` the `mat` CLI ·
`schemas/` JSON Schemas · `bom/` bill of materials · `scripts/` hooks and checks.
