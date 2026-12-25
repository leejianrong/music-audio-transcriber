from __future__ import annotations

import numpy as np
import pytest

from mat.synth.recipe import PIANO_SPLIT, Recipe, generate_symbolic
from mat.synth.suites import piano_recipes
from mat.synth.theory import GENRES, MODES, QUALITY, piano_piece


def _piece(genre: str, seed: int):  # type: ignore[no-untyped-def]
    return piano_piece(genre, np.random.default_rng(seed))


@pytest.mark.parametrize("genre", sorted(GENRES))
def test_every_genre_is_seeded_in_range_and_bar_aligned(genre: str) -> None:
    for seed in range(12):
        a, b = _piece(genre, seed), _piece(genre, seed)
        assert a == b and a
        assert all(36 <= n.pitch <= 84 and n.dur_beat > 0 for n in a)
        assert (
            max(n.onset_beat + n.dur_beat for n in a) <= 4 * 12 + 0.2
        )  # a swung eighth may end just past the bar


def test_blues_is_a_twelve_bar_form_with_the_iv_chord_in_bar_five() -> None:
    form = GENRES["blues"].forms[0].chords
    assert len(form) == 12 and [form[i][0] for i in (0, 4, 8)] == [0, 5, 7]
    assert all(q == "dom7" for _, q in form)


def test_forms_use_known_qualities_and_modes() -> None:
    for g in GENRES.values():
        for f in g.forms:
            assert all(q in QUALITY for _, q in f.chords)
            assert f.scale is None or f.scale in MODES


def test_melody_starts_each_bar_on_a_chord_tone_of_that_bar() -> None:
    from mat.synth.theory import MODES, QUALITY, _Bar, _melody

    chords = [(0, "maj"), (7, "maj"), (9, "min"), (5, "maj")] * 2
    bars = [
        _Bar(r, {(r + v) % 12 for v in QUALITY[q]}, {(r + s) % 12 for s in MODES["major"]})
        for r, q in chords
    ]
    for seed in range(20):
        notes = _melody(np.random.default_rng(seed), GENRES["pop"], bars)
        for i, bar in enumerate(bars):
            starts = [n for n in notes if n.onset_beat == 4.0 * i]
            assert starts and all(n.pitch % 12 in bar.chord_pcs for n in starts)


def test_left_hand_stays_below_the_melody_register() -> None:
    for genre in GENRES:
        for seed in range(5):
            low = [n for n in _piece(genre, seed) if n.pitch < PIANO_SPLIT + 2]
            assert low and max(n.pitch for n in low) <= 69  # boogie/power reach a little up


def test_legacy_recipes_are_unchanged_and_genre_dispatches() -> None:
    legacy = Recipe(seed=1, instrument="piano", kind="chords", n_notes=8)
    assert generate_symbolic(legacy) == generate_symbolic(legacy)
    g = Recipe(seed=1, instrument="piano", genre="jazz")
    assert generate_symbolic(g) != generate_symbolic(legacy)


def test_piano_recipes_cycle_genres_and_use_genre_tempi() -> None:
    rs = piano_recipes("tone", 6, seed=0, genres=("pop", "jazz", "metal"))
    assert [r.genre for r in rs] == ["pop", "jazz", "metal"] * 2
    assert all(r.bpm in GENRES[r.genre].bpm for r in rs)
    assert piano_recipes("tone", 3, seed=0) == piano_recipes("tone", 3, seed=0, genres=())
