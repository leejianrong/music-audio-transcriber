"""Render-from-notes baseline (MUS-29): the simplest reconstruction of a stem.

Each stem's NoteEvents are rendered with a fixed, generic patch per stem (the baseline does not know
which patch made the source) and padded or trimmed to the mix length. Given ground-truth notes this
bounds what a notes-informed refinement can gain over plain synthesis; given transcribed notes it
is the end-to-end render-back baseline. It needs the notes, so it runs in eval, not as a product
separator.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from mat.core.note_events import NoteEvents
from mat.separate.base import Audio
from mat.synth.mix import STEMS, _render_drums_tone
from mat.synth.recipe import ARTICULATION, Recipe, SymNote
from mat.synth.render import render_fluidsynth_timed, render_tone

# Generic General MIDI programs and tone patches, one per stem.
GM_PROGRAM = {"vocals": 52, "bass": 33, "other": 0}
TONE_PATCH = {"vocals": "saw", "bass": "pluck", "other": "sine"}
SECOND = 60.0  # at 60 bpm one beat is one second, so seconds can stand in for beats


def render_stem(
    events: NoteEvents,
    stem: str,
    sr: int,
    length: int,
    renderer: Literal["tone", "fluidsynth"] = "tone",
) -> Audio:
    """Render one stem's notes to exactly `length` samples."""
    if not events.notes:
        return np.zeros(length, dtype=np.float32)
    if stem == "drums":
        sym = [SymNote(n.onset_s, 0.25, n.pitch) for n in events.notes]
        if renderer == "fluidsynth":
            timed = [(n.onset_s, n.offset_s, n.pitch) for n in events.notes]
            audio = render_fluidsynth_timed(timed, 0, True, SECOND, sr)
        else:
            audio = _render_drums_tone(sym, SECOND, sr, 0, length)
    elif renderer == "fluidsynth":
        timed = [(n.onset_s, n.offset_s, n.pitch) for n in events.notes]
        audio = render_fluidsynth_timed(timed, GM_PROGRAM[stem], False, SECOND, sr)
    else:
        sym = [
            SymNote(n.onset_s, (n.offset_s - n.onset_s) / ARTICULATION, n.pitch)
            for n in events.notes
        ]
        recipe = Recipe(
            seed=0,
            instrument="bass" if stem == "bass" else "voice",
            bpm=SECOND,
            patch=TONE_PATCH[stem],
            sample_rate=sr,
        )
        audio = render_tone(recipe, sym)
    out = np.zeros(length, dtype=np.float32)
    n = min(length, len(audio))
    out[:n] = audio[:n]
    return out


class RenderFromNotesSeparator:
    name = "render from notes (ground truth)"

    def __init__(
        self,
        events: dict[str, NoteEvents],
        renderer: Literal["tone", "fluidsynth"] = "tone",
    ) -> None:
        self._events = events
        self._renderer: Literal["tone", "fluidsynth"] = renderer

    def separate(self, mix: Audio, sr: int) -> dict[str, Audio]:
        return {s: render_stem(self._events[s], s, sr, len(mix), self._renderer) for s in STEMS}
