"""The staged chain (ADR-0005, MUS-27): ingest, separate, then transcribe each stem.

Every stage output is addressed by the hash of its inputs and the model version (StageCache), and
written into the job directory so a person can open it:

    <job>/mix.wav               the ingested mix
    <job>/stems/<stem>.wav      one separated stem each
    <job>/notes/<stem>.json     one NoteEvents per stem
    <job>/manifest.json         stage, model, version, input and output hashes, cache hit or miss

Separators here are the dev baselines (identity, HPSS); a separator we train replaces them behind
the same protocol. Reconstruction is out of scope.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf

from mat.core.note_events import (
    NoteEvents,
    NoteWarning,
    Producer,
    Source,
    dump,
)
from mat.pipeline.cache import StageCache, audio_to_bytes, sha256_hex
from mat.separate.base import Audio, Separator
from mat.separate.baselines import HpssSeparator, IdentitySeparator
from mat.synth.mix import STEM_INSTRUMENT, STEMS
from mat.transcribe import poly, pyin

SEPARATORS: dict[str, Callable[[], Separator]] = {
    "identity": IdentitySeparator,
    "hpss": HpssSeparator,
}
SEPARATOR_VERSION = "1"
NO_TRANSCRIBER = "no_transcriber"


@dataclass(frozen=True)
class StageRecord:
    stage: str
    model_id: str
    model_version: str
    input_sha256: list[str]
    output_sha256: str
    cache_hit: bool


@dataclass(frozen=True)
class ChainResult:
    stems: dict[str, Audio]
    notes: dict[str, NoteEvents]
    stages: list[StageRecord]
    manifest: Path


def _stems_to_bytes(stems: dict[str, Audio]) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **stems)  # type: ignore[arg-type]
    return buf.getvalue()


def _stems_from_bytes(data: bytes) -> dict[str, Audio]:
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: np.asarray(z[k], dtype=np.float32) for k in z.files}


def _transcribe_stem(
    stem: str, audio: Audio, sr: int, source_sha: str
) -> tuple[NoteEvents, str, str]:
    """(events, model_id, model_version) for one stem. Stems with no model get an empty result."""
    if stem in ("vocals", "bass"):
        inst: Literal["voice", "bass"] = "voice" if stem == "vocals" else "bass"
        ev = pyin.transcribe_array(audio, sr, inst, source_sha)
        return ev, pyin.MODEL_ID, pyin.MODEL_VERSION
    if stem == "other":
        ev = poly.transcribe_array(audio, sr, source_sha).model_copy(
            update={"instrument": STEM_INSTRUMENT[stem]}
        )
        return ev, poly.MODEL_ID, poly.MODEL_VERSION
    empty = NoteEvents(
        source=Source(sha256=source_sha, duration_s=len(audio) / sr),
        instrument=STEM_INSTRUMENT[stem],
        producer=Producer(model_id="none", model_version="0"),
        notes=[],
        warnings=[NoteWarning(code=NO_TRANSCRIBER, message=f"no transcriber for the {stem} stem")],
    )
    return empty, "none", "0"


def _notes_bytes(stem: str, audio: Audio, sr: int, source_sha: str) -> bytes:
    return dump(_transcribe_stem(stem, audio, sr, source_sha)[0]).encode()


def _notes_from_json(data: bytes) -> NoteEvents:
    return NoteEvents.model_validate_json(data)


def run_chain(
    mix: Audio,
    sr: int,
    job_dir: Path,
    separator: Separator,
    cache: StageCache,
    separator_version: str = SEPARATOR_VERSION,
) -> ChainResult:
    job_dir.mkdir(parents=True, exist_ok=True)
    stages: list[StageRecord] = []
    mix_sha = sha256_hex(audio_to_bytes(mix))
    sf.write(str(job_dir / "mix.wav"), mix, sr, subtype="FLOAT")

    sep = cache.run(
        "separate",
        separator.name,
        separator_version,
        [mix_sha],
        lambda: _stems_to_bytes(separator.separate(mix, sr)),
        {"sr": sr},
    )
    stages.append(
        StageRecord("separate", separator.name, separator_version, [mix_sha], sep.sha256, sep.hit)
    )
    stems = _stems_from_bytes(sep.data)

    (job_dir / "stems").mkdir(exist_ok=True)
    (job_dir / "notes").mkdir(exist_ok=True)
    notes: dict[str, NoteEvents] = {}
    for stem in STEMS:
        audio = stems[stem]
        sf.write(str(job_dir / "stems" / f"{stem}.wav"), audio, sr, subtype="FLOAT")
        stem_sha = sha256_hex(audio_to_bytes(audio))
        model_id, model_version = _ids(stem)
        res = cache.run(
            "transcribe",
            model_id,
            model_version,
            [stem_sha],
            partial(_notes_bytes, stem, audio, sr, mix_sha),
            {"stem": stem, "sr": sr, "source": mix_sha},
        )
        stages.append(
            StageRecord(
                f"transcribe:{stem}", model_id, model_version, [stem_sha], res.sha256, res.hit
            )
        )
        notes[stem] = _notes_from_json(res.data)
        (job_dir / "notes" / f"{stem}.json").write_bytes(res.data)

    manifest = job_dir / "manifest.json"
    manifest.write_text(
        json.dumps(
            {"mix_sha256": mix_sha, "sample_rate": sr, "stages": [s.__dict__ for s in stages]},
            indent=2,
        )
        + "\n"
    )
    return ChainResult(stems=stems, notes=notes, stages=stages, manifest=manifest)


def _ids(stem: str) -> tuple[str, str]:
    if stem in ("vocals", "bass"):
        return pyin.MODEL_ID, pyin.MODEL_VERSION
    if stem == "other":
        return poly.MODEL_ID, poly.MODEL_VERSION
    return "none", "0"
