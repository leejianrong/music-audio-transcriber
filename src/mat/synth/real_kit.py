"""Recording kit for the real eval clips (MUS-36): what to play, and a click to play it against.

For each clip we write a ground-truth MIDI and a click track with a count-in. The MIDI already
includes the count-in, so a recording made from the start of the click lines up with it (the eval
then only searches a small residual shift). Open the MIDI in any notation program to read the part.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf

from mat.core import midi
from mat.core.note_events import Beat, Note, NoteEvents, Producer, Source
from mat.synth.recipe import Recipe, beat_seconds, generate_symbolic
from mat.synth.render import TAIL_S, note_times

SR = 44100
COUNT_IN_BEATS = 4


def _click(n_beats: int, spb: float) -> np.ndarray:
    """A click on every beat, louder on the first of each bar of four."""
    out = np.zeros(int((n_beats * spb + TAIL_S) * SR), dtype=np.float32)
    t = np.arange(int(0.03 * SR)) / SR
    for k in range(n_beats):
        tone = np.sin(2 * np.pi * (1500 if k % 4 == 0 else 1000) * t) * np.exp(-t * 120)
        start = int(round(k * spb * SR))
        out[start : start + len(tone)] += (0.8 if k % 4 == 0 else 0.5) * tone
    return out


def write_real_kit(
    out_dir: Path, instrument: Literal["voice", "bass"], n: int, seed: int
) -> list[Path]:
    """Write `<instrument>_<nn>.mid` into out_dir and `click/<instrument>_<nn>.wav` beside it."""
    (out_dir / "click").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    written: list[Path] = []
    for i in range(n):
        recipe = Recipe(
            seed=int(rng.integers(0, 2**31 - 1)),
            instrument=instrument,
            kind="melody",
            n_notes=int(rng.integers(14, 22)),
            bpm=float(rng.choice([70.0, 80.0, 90.0])),
        )
        spb = beat_seconds(recipe)
        lead = COUNT_IN_BEATS * spb
        timed = note_times(recipe, generate_symbolic(recipe))
        end = lead + max(off for _, off, _ in timed)
        n_beats = int(np.ceil(end / spb)) + 1
        events = NoteEvents(
            source=Source(sha256="0" * 64, duration_s=end),
            instrument=instrument,
            producer=Producer(model_id="ground-truth", model_version="real-kit-v1"),
            beats=[Beat(t_s=k * spb, is_downbeat=k % 4 == 0) for k in range(n_beats)],
            notes=[
                Note(id=f"n{j}", onset_s=lead + on, offset_s=lead + off, pitch=p, confidence=1.0)
                for j, (on, off, p) in enumerate(timed)
            ],
        )
        name = f"{instrument}_{i:02d}"
        mid = out_dir / f"{name}.mid"
        midi.write_midi(events, mid)
        sf.write(str(out_dir / "click" / f"{name}.wav"), _click(n_beats, spb), SR)
        written.append(mid)
    return written
