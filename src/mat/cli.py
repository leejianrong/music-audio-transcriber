"""The `mat` command line. Exit codes: 0 ok, 1 runtime error, 2 usage error."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import socket
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from mat import bom
from mat.core import midi
from mat.core.note_events import dump, schema_text
from mat.eval.suite import format_report, run_mono
from mat.synth.generate import build_clip, write_clip
from mat.synth.recipe import Recipe
from mat.synth.render import fetch_soundfont
from mat.transcribe.audio_io import AudioDecodeError
from mat.transcribe.pyin import transcribe_file


def _emit(obj: Any, as_json: bool, text: str) -> None:
    print(json.dumps(obj, indent=2) if as_json else text)


def cmd_transcribe(a: argparse.Namespace) -> int:
    src = Path(a.file)
    try:
        if a.instrument == "piano":
            from mat.transcribe import poly

            events = poly.transcribe_file(src)  # classical baseline, not the product model
        else:
            events = transcribe_file(src, a.instrument)
    except AudioDecodeError as e:
        _emit({"error": {"code": "decode_failed", "message": str(e)}}, a.json, f"error: {e}")
        return 1
    out = Path(a.out) if a.out else src.parent
    out.mkdir(parents=True, exist_ok=True)
    notes_path, midi_path = out / f"{src.stem}.notes.json", out / f"{src.stem}.mid"
    notes_path.write_text(dump(events))
    midi.write_midi(events, midi_path)
    summary = {
        "notes": len(events.notes),
        "warnings": [w.code for w in events.warnings],
        "notes_json": str(notes_path),
        "midi": str(midi_path),
    }
    _emit(summary, a.json, f"{len(events.notes)} notes -> {notes_path}, {midi_path}")
    for w in events.warnings:
        print(f"warning: {w.code}: {w.message}", file=sys.stderr)
    return 0


def cmd_synth_generate(a: argparse.Namespace) -> int:
    recipe = Recipe.load(Path(a.recipe))
    paths = write_clip(build_clip(recipe), Path(a.out), a.name)
    _emit({k: str(v) for k, v in paths.items()}, a.json, "\n".join(str(p) for p in paths.values()))
    return 0


def cmd_synth_real_kit(a: argparse.Namespace) -> int:
    from mat.synth.real_kit import write_real_kit

    paths = write_real_kit(Path(a.out), a.instrument, a.n, a.seed)
    _emit([str(p) for p in paths], a.json, "\n".join(str(p) for p in paths))
    return 0


def cmd_synth_band(a: argparse.Namespace) -> int:
    from mat.synth.band import band_recipes
    from mat.synth.mix import build_mix, write_mix

    genres = _genres(a.genre) or _genres("all")
    paths = [
        str(write_mix(build_mix(r), Path(a.out), f"{r.genre}_{i}"))
        for i, r in enumerate(band_recipes(genres, a.n, a.seed))
    ]
    _emit(paths, a.json, "\n".join(paths))
    return 0


def cmd_mine(a: argparse.Namespace) -> int:
    import json

    from mat.mine.drums import mine_drums
    from mat.mine.harmony import mine_midis

    root = Path(a.dir).expanduser()
    stats = (
        mine_drums(root, a.top)
        if a.kind == "drums"
        else mine_midis(sorted(root.glob(a.glob)), a.top)
    )
    out = Path(a.out).expanduser() if a.out else Path.home() / ".cache/mat/stats" / f"{a.kind}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=1) + "\n")
    _emit({"stats": str(out)}, a.json, str(out))
    return 0


def cmd_train_shards(a: argparse.Namespace) -> int:
    from mat.train.shards import write_shards

    manifest = write_shards(
        Path(a.out).expanduser(), a.split, a.n, a.seed, renderer=a.renderer,
        genres=_genres(a.genre), human=a.human,
    )  # fmt: skip
    _emit({"manifest": str(manifest)}, a.json, str(manifest))
    return 0


def cmd_train_fit(a: argparse.Namespace) -> int:
    from mat.train.loop import fit  # needs the optional torch group

    r = fit(
        Path(a.data).expanduser(), Path(a.out).expanduser(), steps=a.steps, batch=a.batch,
        frames=a.frames, lr=a.lr, eval_every=a.eval_every, patience=a.patience, seed=a.seed,
        device=a.device,
    )  # fmt: skip
    _emit(r, a.json, f"step {int(r['step'])}, best val F1 {r['best_val_f1']:.3f}")
    return 0


def cmd_synth_corpus(a: argparse.Namespace) -> int:
    from mat.synth.suites import write_piano_corpus

    manifest = write_piano_corpus(Path(a.out), a.n, a.seed, a.renderer)
    _emit({"manifest": str(manifest)}, a.json, str(manifest))
    return 0


def cmd_chain(a: argparse.Namespace) -> int:
    import soundfile as sf

    from mat.pipeline.cache import StageCache
    from mat.pipeline.chain import SEPARATORS, run_chain
    from mat.worker.ingest import SAMPLE_RATE, IngestError, ingest

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="mat-chain-") as tmp:
            ing = ingest(Path(a.file), Path(tmp), a.max_duration, a.max_bytes)
            mix, _ = sf.read(str(ing.path), dtype="float32", always_2d=True)
            result = run_chain(
                mix.mean(axis=1).astype("float32"),
                SAMPLE_RATE,
                out,
                SEPARATORS[a.separator](),
                StageCache(Path(a.cache) if a.cache else out / ".cache"),
            )
    except IngestError as e:
        _emit({"error": {"code": e.kind, "message": e.message}}, a.json, f"error: {e.message}")
        return 1
    summary = {
        "manifest": str(result.manifest),
        "notes": {s: len(n.notes) for s, n in result.notes.items()},
        "cache_hits": [r.stage for r in result.stages if r.cache_hit],
    }
    _emit(summary, a.json, f"{result.manifest}\n" + json.dumps(summary["notes"]))
    return 0


def cmd_fetch_soundfont(a: argparse.Namespace) -> int:
    path = fetch_soundfont()
    _emit({"soundfont": str(path)}, a.json, str(path))
    return 0


def _genres(arg: str) -> tuple[str, ...]:
    from mat.synth.theory import GENRES

    return tuple(GENRES) if arg == "all" else tuple(g for g in arg.split(",") if g)


def cmd_eval(a: argparse.Namespace) -> int:
    if a.renderer == "sfizz" and a.suite != "piano":
        print("error: the sfizz renderer is only wired into --suite piano", file=sys.stderr)
        return 2
    if a.suite == "separation":
        from mat.eval.separation import format_separation, run_separation

        sep_report = run_separation(a.renderer, min(a.n, 12) if a.n == 24 else a.n, a.seed)
        _emit(
            {"summary": sep_report.summary(), "sdr": sep_report.sdr, "si_sdr": sep_report.si_sdr},
            a.json,
            format_separation(sep_report),
        )
        return 0
    if a.suite == "piano":
        from mat.eval.piano import format_piano, run_piano

        if a.model:
            from mat.train.shards import split_seed
            from mat.train.transcriber import load_transcriber

            # held-out clips: the test split's recipes, so the baseline and the model are scored
            # on audio the model never trained on (match --renderer/--genre/--human to the shards)
            seed = split_seed(a.seed, "test")
            reports = [
                run_piano(a.renderer, a.n, seed, human=a.human, genres=_genres(a.genre)),
                run_piano(
                    a.renderer, a.n, seed, load_transcriber(Path(a.model).expanduser()),
                    f"piano-onsets-frames ({Path(a.model).name})", a.human, _genres(a.genre),
                ),
            ]  # fmt: skip
            _emit([r.summary() for r in reports], a.json, "\n".join(map(format_piano, reports)))
            return 0
        piano_report = run_piano(a.renderer, a.n, a.seed, human=a.human, genres=_genres(a.genre))
        _emit(piano_report.summary(), a.json, format_piano(piano_report))
        return 0
    real = Path(a.real_dir) if a.real_dir else None
    report = run_mono(a.renderer, a.n, a.seed, real)
    _emit(report.to_dict(), a.json, format_report(report))
    return 0


def ops_default_liveness() -> Path:
    from mat.worker.ops import DEFAULT_LIVENESS

    return DEFAULT_LIVENESS


def cmd_ingest(a: argparse.Namespace) -> int:
    from mat.worker.ingest import IngestError, ingest

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        res = ingest(Path(a.file), out, a.max_duration, a.max_mb * 1024 * 1024)
    except IngestError as e:
        _emit(
            {"error": {"code": e.kind, "message": e.message}},
            a.json,
            f"error: {e.kind}: {e.message}",
        )
        return 1
    summary = {"path": str(res.path), "duration_s": res.duration_s, "format": res.source_format}
    _emit(summary, a.json, f"{res.path} ({res.duration_s:.1f} s, from {res.source_format})")
    return 0


def cmd_worker(a: argparse.Namespace) -> int:
    import httpx

    from mat.worker import ops
    from mat.worker.client import WorkerClient
    from mat.worker.protocol import ApiError
    from mat.worker.runner import WorkerConfig, run

    liveness = Path(a.liveness_file)
    if a.healthcheck:
        ok, reason = ops.check_health(liveness, a.max_age)
        print(reason)
        return 0 if ok else 1

    token = os.environ.get("MAT_WORKER_TOKEN", "")
    if not token or not a.api_url:
        print(
            "error: set MAT_WORKER_TOKEN (the sbsw_ credential, never taken from argv) "
            "and --api-url or MAT_API_URL",
            file=sys.stderr,
        )
        return 2
    ops.configure_logging(a.log_format)
    worker_id = a.worker_id or f"{socket.gethostname()}-{os.getpid()}"
    http = None
    if a.audit_file:
        http = httpx.Client(
            timeout=httpx.Timeout(60.0, connect=10.0),
            event_hooks={"request": [ops.audit_hook(Path(a.audit_file))]},
        )
    client = WorkerClient(a.api_url, token, worker_id, http=http)
    cfg = WorkerConfig(
        max_duration_s=a.max_duration,
        max_bytes=a.max_mb * 1024 * 1024,
        wait_seconds=a.wait,
        liveness_file=liveness,
        max_job_s=a.max_job_seconds,
    )
    stop = threading.Event()

    def on_signal(signum: int, _frame: object) -> None:
        if stop.is_set():  # a second signal means "now": the lease will lapse and the job re-queue
            os._exit(130)
        logging.getLogger("mat.worker").info(
            "signal %d: finishing the current job, then exiting",
            signum,
            extra={"event": "shutdown-requested"},
        )
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, on_signal)
    try:
        handled = run(client, cfg, stop, once=a.once)
    except ApiError as e:
        print(f"error: the API refused the worker credential ({e.kind})", file=sys.stderr)
        return 1
    print(f"handled {handled} job(s)")
    return 0


def cmd_schema(_: argparse.Namespace) -> int:
    sys.stdout.write(schema_text())
    return 0


def cmd_bom_check(a: argparse.Namespace) -> int:
    probs = bom.problems(
        bom.load(),
        paid_path_only=a.paid_path,
        serving=bom.load_serving() if a.paid_path else None,
    )
    if probs:
        print("\n".join(probs))
        return 1
    print("bom ok")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mat", description="Music audio transcriber")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("transcribe", help="audio -> NoteEvents JSON and MIDI")
    t.add_argument("file")
    t.add_argument(
        "--instrument",
        required=True,
        choices=["voice", "bass", "piano"],
        help="piano uses the classical baseline until our own model exists",
    )
    t.add_argument("-o", "--out", help="output directory (default: next to the input)")
    t.add_argument("--json", action="store_true")
    t.set_defaults(fn=cmd_transcribe)

    s = sub.add_parser("synth", help="synthetic data")
    ssub = s.add_subparsers(dest="synth_cmd", required=True)
    g = ssub.add_parser("generate", help="render a recipe to audio plus ground truth")
    g.add_argument("--recipe", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--name", default="clip")
    g.add_argument("--json", action="store_true")
    g.set_defaults(fn=cmd_synth_generate)
    ch = sub.add_parser("chain", help="ingest, separate and transcribe each stem (dev baselines)")
    ch.add_argument("file")
    ch.add_argument("--out", required=True, help="job directory; artifacts are written here")
    ch.add_argument("--separator", default="hpss", choices=["identity", "hpss"])
    ch.add_argument("--cache", help="stage cache directory (default: <out>/.cache)")
    ch.add_argument("--max-duration", type=float, default=600.0)
    ch.add_argument("--max-bytes", type=int, default=200 * 1024**2)
    ch.add_argument("--json", action="store_true")
    ch.set_defaults(fn=cmd_chain)
    rk = ssub.add_parser(
        "real-kit", help="write melodies (MIDI) and click tracks to record against"
    )
    rk.add_argument("--out", default="data/real")
    rk.add_argument("--instrument", required=True, choices=["voice", "bass"])
    rk.add_argument("-n", type=int, default=10)
    rk.add_argument("--seed", type=int, default=0)
    rk.add_argument("--json", action="store_true")
    rk.set_defaults(fn=cmd_synth_real_kit)
    c = ssub.add_parser("corpus", help="render a seeded piano corpus with ground truth")
    c.add_argument("--out", required=True)
    c.add_argument("-n", type=int, default=24)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--renderer", default="tone", choices=["tone", "fluidsynth"])
    c.add_argument("--json", action="store_true")
    c.set_defaults(fn=cmd_synth_corpus)
    b = ssub.add_parser(
        "band", help="band mixes (drums, bass, guitar, keys, lead) with exact stems"
    )
    b.add_argument("--genre", default="all", help="a genre, a,b list, or 'all'")
    b.add_argument("--out", default="data/band")
    b.add_argument("-n", type=int, default=6)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--json", action="store_true")
    b.set_defaults(fn=cmd_synth_band)
    f = ssub.add_parser("fetch-soundfont", help="download MuseScore_General (MIT) and verify it")
    f.add_argument("--json", action="store_true")
    f.set_defaults(fn=cmd_fetch_soundfont)

    m = sub.add_parser("mine", help="count patterns in a symbolic dataset (never copies notes)")
    m.add_argument("kind", choices=["drums", "midi"], help="drums: Groove MIDI layout; midi: files")
    m.add_argument("--dir", required=True)
    m.add_argument("--glob", default="**/all_src.mid", help="midi: which files under --dir")
    m.add_argument("--out", help="default ~/.cache/mat/stats/<kind>.json")
    m.add_argument("--top", type=int, default=50)
    m.add_argument("--json", action="store_true")
    m.set_defaults(fn=cmd_mine)

    t = sub.add_parser("train", help="training data for the piano model")
    tsub = t.add_subparsers(dest="train_cmd", required=True)
    sh = tsub.add_parser("shards", help="render clips into .npz shards (int16 audio + rolls)")
    sh.add_argument("--out", required=True, help="outside the repo, e.g. ~/.cache/mat/train")
    sh.add_argument("--split", choices=["train", "val", "test"], required=True)
    sh.add_argument("-n", type=int, default=256)
    sh.add_argument("--seed", type=int, default=0)
    sh.add_argument("--renderer", default="sfizz", choices=["tone", "fluidsynth", "sfizz"])
    sh.add_argument("--genre", default="all", help="comma list or 'all'")
    sh.add_argument("--human", type=float, default=1.0)
    sh.add_argument("--json", action="store_true")
    sh.set_defaults(fn=cmd_train_shards)
    ft = tsub.add_parser("fit", help="train the piano model (needs `uv sync --group train`)")
    ft.add_argument("--data", required=True, help="the --out of `mat train shards`")
    ft.add_argument("--out", required=True, help="checkpoints and log.jsonl; rerun to resume")
    ft.add_argument("--steps", type=int, default=20000)
    ft.add_argument("--batch", type=int, default=16)
    ft.add_argument("--frames", type=int, default=256)
    ft.add_argument("--lr", type=float, default=6e-4)
    ft.add_argument("--eval-every", type=int, default=500)
    ft.add_argument("--patience", type=int, default=3, help="stop after N evals without gain")
    ft.add_argument("--seed", type=int, default=0)
    ft.add_argument("--device", default=None)
    ft.add_argument("--json", action="store_true")
    ft.set_defaults(fn=cmd_train_fit)

    e = sub.add_parser("eval", help="score transcribers on synthetic and real clips")
    e.add_argument("--suite", default="mono", choices=["mono", "separation", "piano"])
    e.add_argument("--renderer", default="tone", choices=["tone", "fluidsynth", "sfizz"])
    e.add_argument("--genre", default="", help="piano suite: a genre, a,b list, or 'all'")
    e.add_argument("--human", type=float, default=0.0, help="piano suite: humanize 0..1")
    e.add_argument(
        "--model",
        help="piano suite: a best.pt; scores it and the baseline on the test split",
    )
    e.add_argument("--n", type=int, default=24)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--real-dir")
    e.add_argument("--json", action="store_true")
    e.set_defaults(fn=cmd_eval)

    ig = sub.add_parser("ingest", help="validate and decode an upload to mono 44.1 kHz wav")
    ig.add_argument("file")
    ig.add_argument("-o", "--out", default=tempfile.gettempdir())
    ig.add_argument("--max-duration", type=float, default=600.0)
    ig.add_argument("--max-mb", type=int, default=200)
    ig.add_argument("--json", action="store_true")
    ig.set_defaults(fn=cmd_ingest)

    w = sub.add_parser("worker", help="pull audio jobs from sibei-score and transcribe them")
    w.add_argument("--api-url", default=os.environ.get("MAT_API_URL"))
    w.add_argument("--worker-id")
    w.add_argument("--once", action="store_true", help="process at most one job, then exit")
    w.add_argument("--wait", type=int, default=20, help="long-poll seconds per claim (0-30)")
    w.add_argument("--max-duration", type=float, default=600.0)
    w.add_argument("--max-mb", type=int, default=200)
    w.add_argument(
        "--max-job-seconds",
        type=float,
        default=1800.0,
        help="stop heartbeating a job after this long",
    )
    w.add_argument(
        "--log-format", choices=["text", "json"], default=os.environ.get("MAT_LOG_FORMAT", "text")
    )
    w.add_argument("--liveness-file", default=str(ops_default_liveness()))
    w.add_argument(
        "--healthcheck", action="store_true", help="exit 0 if the worker loop ticked recently"
    )
    w.add_argument(
        "--max-age", type=float, default=90.0, help="health check: seconds since the last tick"
    )
    w.add_argument(
        "--audit-file", help="append {host, authorization: bool} per outbound request (no values)"
    )
    w.set_defaults(fn=cmd_worker)

    sc = sub.add_parser("schema", help="print the NoteEvents v1 JSON Schema")
    sc.set_defaults(fn=cmd_schema)

    b = sub.add_parser("bom", help="bill of materials")
    bsub = b.add_subparsers(dest="bom_cmd", required=True)
    bc = bsub.add_parser("check", help="fail on incomplete rows")
    bc.add_argument(
        "--paid-path", action="store_true", help="also fail on unreviewed paid-path rows"
    )
    bc.set_defaults(fn=cmd_bom_check)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except (FileNotFoundError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
