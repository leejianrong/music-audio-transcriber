from __future__ import annotations

import dataclasses

from mat.synth.generate import build_clip
from mat.synth.recipe import Recipe, generate_symbolic
from mat.synth.render import note_times, note_velocities, pedal_spans

BASE = Recipe(seed=3, instrument="piano", kind="chords", n_notes=10, bpm=100.0)
HUMAN = dataclasses.replace(BASE, human=1.0)


def test_human_zero_stays_on_the_grid() -> None:
    notes = generate_symbolic(BASE)
    on_grid = [round(n.onset_beat * 0.6, 9) for n in notes]
    assert [round(on, 9) for on, _, _ in note_times(BASE, notes)] == on_grid
    assert note_velocities(BASE, notes) is None and pedal_spans(BASE, notes) == []


def test_humanized_timing_is_seeded_and_splits_chords() -> None:
    notes = generate_symbolic(HUMAN)
    assert note_times(HUMAN, notes) == note_times(HUMAN, notes)
    times = note_times(HUMAN, notes)
    assert all(off > on >= 0 for on, off, _ in times)
    first_chord = {on for (on, _, _), n in zip(times, notes, strict=True) if n.onset_beat == 0.0}
    assert len(first_chord) > 1  # notes written together are not struck together


def test_humanized_velocity_varies_and_melody_is_louder() -> None:
    notes = generate_symbolic(HUMAN)
    vel = note_velocities(HUMAN, notes)
    assert vel is not None and all(1 <= v <= 127 for v in vel) and len(set(vel)) > 3
    hi = [v for v, n in zip(vel, notes, strict=True) if n.pitch >= 55]
    lo = [v for v, n in zip(vel, notes, strict=True) if n.pitch < 50]
    assert sum(hi) / len(hi) > sum(lo) / len(lo)


def test_pedal_is_lifted_between_bars_and_truth_keeps_key_times() -> None:
    notes = generate_symbolic(HUMAN)
    spans = pedal_spans(HUMAN, notes)
    assert (
        spans
        and all(b > a for a, b in spans)
        and all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1))
    )
    clip = build_clip(HUMAN)
    assert [round(n.onset_s, 6) for n in clip.truth.notes] == [
        round(on, 6) for on, _, _ in note_times(HUMAN, clip.symbolic)
    ]
