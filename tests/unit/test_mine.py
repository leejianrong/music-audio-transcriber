from __future__ import annotations

from pathlib import Path

import numpy as np
import pretty_midi

from mat.mine.drums import bar_masks, mine_drums
from mat.mine.harmony import chord_of, key_of, mine_midis

BEAT = 0.5  # 120 bpm


def _drum_midi(path: Path, bars: int = 4) -> None:
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    d = pretty_midi.Instrument(program=0, is_drum=True)
    for bar in range(bars):
        t0 = bar * 4 * BEAT
        for beat in (0, 2):
            d.notes.append(pretty_midi.Note(90, 36, t0 + beat * BEAT, t0 + beat * BEAT + 0.05))
        for beat in (1, 3):
            d.notes.append(pretty_midi.Note(90, 38, t0 + beat * BEAT, t0 + beat * BEAT + 0.05))
        for k in range(8):
            d.notes.append(pretty_midi.Note(60, 42, t0 + k * BEAT / 2, t0 + k * BEAT / 2 + 0.05))
    pm.instruments.append(d)
    pm.write(str(path))


def test_drum_bars_become_sixteenth_slot_masks(tmp_path: Path) -> None:
    _drum_midi(tmp_path / "a.mid")
    bars = bar_masks(pretty_midi.PrettyMIDI(str(tmp_path / "a.mid")))
    assert len(bars) == 4
    assert bars[0]["kick"] == (1 << 0) | (1 << 8)
    assert bars[0]["snare"] == (1 << 4) | (1 << 12)
    assert bars[0]["hat"] == sum(1 << s for s in range(0, 16, 2))


def test_mine_drums_counts_a_repeated_bar_per_style_family(tmp_path: Path) -> None:
    _drum_midi(tmp_path / "a.mid")
    (tmp_path / "info.csv").write_text(
        "style,beat_type,time_signature,midi_filename\n"
        "rock/groove1,beat,4-4,a.mid\nrock/groove2,beat,6-8,a.mid\n"
    )
    stats = mine_drums(tmp_path)
    group = stats["groups"]["rock/beat"]
    assert group["bars"] == 4  # the 6-8 row is skipped
    assert group["patterns"][0]["count"] == 4


def _song(path: Path, tonic: int, chords: list[tuple[int, tuple[int, ...]]], reps: int = 2) -> None:
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    keys = pretty_midi.Instrument(program=0)
    bass = pretty_midi.Instrument(program=33)
    for i, (root, ivs) in enumerate(chords * reps):
        t0, t1 = i * 2.0, i * 2.0 + 1.9
        for iv in ivs:
            keys.notes.append(pretty_midi.Note(80, 60 + tonic + root + iv, t0, t1))
        bass.notes.append(pretty_midi.Note(80, 36 + tonic + root, t0, t1))
    pm.instruments += [keys, bass]
    pm.write(str(path))


MAJ, MIN = (0, 4, 7), (0, 3, 7)
POP = [(0, MAJ), (7, MAJ), (9, MIN), (5, MAJ)]


def test_chord_of_names_root_and_quality() -> None:
    prof = np.zeros(12)
    prof[[2, 6, 9]] = 1.0
    assert chord_of(prof) == (2, "maj")
    prof = np.zeros(12)
    prof[[9, 0, 4]] = 1.0
    assert chord_of(prof) == (9, "min")


def test_key_of_prefers_the_tonic_that_holds_the_chords() -> None:
    chords = [(0, "maj"), (7, "maj"), (9, "min"), (5, "maj")] * 2
    assert key_of(chords) == (0, "major")


def test_a_pop_loop_is_mined_relative_to_its_key_in_any_transposition(tmp_path: Path) -> None:
    for tonic in (0, 2, 7):
        _song(tmp_path / f"s{tonic}.mid", tonic, POP)
    stats = mine_midis(sorted(tmp_path.glob("*.mid")))
    assert stats["files"] == {"used": 3, "skipped": 0}
    top = stats["progressions"][0]
    assert top["chords"] == [[0, "maj"], [7, "maj"], [9, "min"], [5, "maj"]]
    assert top["count"] == 6  # two four-bar windows in each of three songs
    assert stats["modes"] == {"major": 3}


def test_short_and_corrupt_files_are_skipped_not_fatal(tmp_path: Path) -> None:
    _song(tmp_path / "short.mid", 0, POP, reps=1)  # four bars only
    (tmp_path / "bad.mid").write_bytes(b"not midi")
    stats = mine_midis(sorted(tmp_path.glob("*.mid")))
    assert stats["files"] == {"used": 0, "skipped": 2}
