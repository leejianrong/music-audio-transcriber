from __future__ import annotations

import numpy as np
import pytest

from mat.synth.band import GUITAR, KEYS, PROGRAMS, ROLES, band_piece, band_recipes
from mat.synth.mix import MixRecipe, symbolic_stems
from mat.synth.theory import GENRES, QUALITY, plan


@pytest.mark.parametrize("genre", sorted(GENRES))
def test_band_roles_are_seeded_in_range_and_fit_the_form(genre: str) -> None:
    for seed in range(8):
        a = band_piece(genre, np.random.default_rng(seed))
        assert a == band_piece(genre, np.random.default_rng(seed))
        bars = len(plan(genre, np.random.default_rng(seed)).bars)
        assert set(a) <= set(ROLES) and {"bass", "guitar", "keys", "lead"} <= set(a)
        for role, notes in a.items():
            assert notes and all(n.dur_beat > 0 and n.onset_beat >= 0 for n in notes)
            assert max(n.onset_beat + n.dur_beat for n in notes) <= 4 * bars + 0.5
            if role != "drums":
                assert all(20 <= n.pitch <= 96 for n in notes)


def test_classical_has_no_drums_and_the_rest_do() -> None:
    assert "drums" not in band_piece("classical", np.random.default_rng(0))
    for g in set(GENRES) - {"classical"}:
        assert band_piece(g, np.random.default_rng(0))["drums"]


def test_the_bass_plays_the_chord_root_on_the_downbeat_of_each_bar() -> None:
    for genre in ("pop", "rock", "blues", "jazz", "classical", "metal"):
        for seed in range(6):
            pl = plan(genre, np.random.default_rng(seed))
            bass = band_piece(genre, np.random.default_rng(seed))["bass"]
            for i, bar in enumerate(pl.bars):
                first = min(
                    (n for n in bass if n.onset_beat >= 4.0 * i), key=lambda n: n.onset_beat
                )
                assert first.pitch % 12 == bar.root_pc


def test_jazz_walking_bass_approaches_the_next_root_by_a_semitone() -> None:
    for seed in range(6):
        pl = plan("jazz", np.random.default_rng(seed))
        bass = band_piece("jazz", np.random.default_rng(seed))["bass"]
        for i in range(len(pl.bars) - 1):
            last = max(
                (n for n in bass if n.onset_beat < 4.0 * (i + 1)), key=lambda n: n.onset_beat
            )
            assert (pl.bars[i + 1].root_pc - last.pitch) % 12 in (1, 11)


def test_guitar_and_keys_stay_on_the_chord_of_each_bar() -> None:
    for genre in GENRES:
        pl = plan(genre, np.random.default_rng(3))
        parts = band_piece(genre, np.random.default_rng(3))
        for role in ("guitar", "keys"):
            for n in parts[role]:
                bar = pl.bars[int(n.onset_beat // 4.0)]
                ok = {(bar.root_pc + v) % 12 for v in QUALITY[bar.quality]}
                assert n.pitch % 12 in ok, (genre, role, n)


def test_every_genre_has_programs_and_comping_choices() -> None:
    assert set(PROGRAMS) == set(GENRES) == set(GUITAR) == set(KEYS)


def test_band_recipes_cycle_genres_and_dispatch_through_the_mix_recipe() -> None:
    rs = band_recipes(("pop", "jazz"), 4, seed=1)
    assert [r.genre for r in rs] == ["pop", "jazz", "pop", "jazz"]
    r = rs[1]
    assert all(r.patches[k].startswith("gm:") for k in ("bass", "guitar", "keys", "lead"))
    assert r.bars == len(plan("jazz", np.random.default_rng(r.seed)).bars)
    assert symbolic_stems(r) == symbolic_stems(r)
    assert set(symbolic_stems(r)) == set(ROLES)
    assert MixRecipe(seed=1).genre == ""
