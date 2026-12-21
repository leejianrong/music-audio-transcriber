from pathlib import Path

import pretty_midi
import soundfile as sf

from mat.core import midi
from mat.eval.suite import run_mono
from mat.synth.real_kit import COUNT_IN_BEATS, SR, write_real_kit
from mat.synth.recipe import ARTICULATION, Recipe, SymNote
from mat.synth.render import render_tone


def _spb(mid: Path) -> float:
    return 60.0 / float(pretty_midi.PrettyMIDI(str(mid)).get_tempo_changes()[1][0])


def test_kit_is_seeded_and_the_click_covers_the_part_after_a_count_in(tmp_path: Path) -> None:
    a = write_real_kit(tmp_path / "a", "bass", 2, seed=4)
    b = write_real_kit(tmp_path / "b", "bass", 2, seed=4)
    assert [p.read_bytes() for p in a] == [p.read_bytes() for p in b]
    truth = midi.from_midi(a[0], "bass")
    click, sr = sf.read(str(tmp_path / "a" / "click" / "bass_00.wav"))
    assert sr == SR and len(click) / sr >= truth.notes[-1].offset_s
    guide, _ = sf.read(str(tmp_path / "a" / "guide" / "bass_00.wav"))
    t0 = int(truth.notes[0].onset_s * sr)
    assert len(guide) >= len(click) and abs(guide[t0:]).mean() > 2 * abs(click[t0:]).mean()
    assert abs(guide[:t0] - click[:t0]).max() < 1e-3  # count-in: click only, no melody yet
    assert truth.notes[0].onset_s >= COUNT_IN_BEATS * _spb(a[0]) - 1e-3


def test_a_recording_that_follows_the_kit_scores_as_a_real_clip(tmp_path: Path) -> None:
    (mid,) = write_real_kit(tmp_path, "voice", 1, seed=1)
    truth = midi.from_midi(mid, "voice")
    spb = _spb(mid)
    # "record" the part with a tone voice, in time with the click: silence through the count-in
    notes = [
        SymNote(n.onset_s / spb, (n.offset_s - n.onset_s) / spb / ARTICULATION, n.pitch)
        for n in truth.notes
    ]
    r = Recipe(seed=0, instrument="voice", bpm=60.0 / spb, sample_rate=22050)
    sf.write(str(tmp_path / "voice_00.wav"), render_tone(r, notes), 22050)
    report = run_mono("tone", 1, 0, tmp_path)
    assert report.real and report.real[0].f1 > 0.8
