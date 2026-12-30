import numpy as np

from mat.train.data import ClipView, crop
from mat.train.decode import notes_from_rolls
from mat.train.shards import HOP, KEYS, LOW, SR, piano_rolls

from .test_shards import truth


def rolls(frames: int = 40) -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((frames, KEYS)), np.zeros((frames, KEYS))


def test_a_note_runs_from_its_onset_peak_while_the_frame_roll_holds() -> None:
    on, fr = rolls()
    on[5, 3] = 0.9
    fr[5:12, 3] = 0.8
    ((a, b, p),) = notes_from_rolls(on, fr)
    assert p == LOW + 3 and a == 5 * HOP / SR and b == 12 * HOP / SR


def test_a_repeated_key_starts_a_new_note_at_the_second_onset() -> None:
    on, fr = rolls()
    on[5, 0] = on[10, 0] = 0.9
    fr[5:20, 0] = 0.9
    notes = notes_from_rolls(on, fr)
    assert [(round(a * SR / HOP), round(b * SR / HOP)) for a, b, _ in notes] == [(5, 10), (10, 20)]


def test_a_weak_onset_is_ignored_and_a_plateau_gives_one_note() -> None:
    on, fr = rolls()
    on[3, 1] = 0.3
    on[8, 2] = on[9, 2] = 0.9
    assert [p for _, _, p in notes_from_rolls(on, fr)] == [LOW + 2]


def test_true_rolls_decode_back_to_the_true_notes() -> None:
    on, fr = piano_rolls(truth((0.5, 1.0, 60), (0.5, 1.5, 64), (1.0, 1.4, 60)), SR * 2)
    got = notes_from_rolls(on.astype(float), fr.astype(float))
    assert [(round(a, 1), p) for a, _, p in got] == [(0.5, 60), (0.5, 64), (1.0, 60)]
    assert all(abs(b - a - d) < 0.05 for (a, b, _), d in zip(got, (0.5, 1.0, 0.4), strict=True))


def test_a_crop_keeps_audio_and_labels_aligned() -> None:
    n = SR * 3
    audio = np.zeros(n, np.int16)
    on, fr = np.zeros((n // HOP + 1, KEYS), np.uint8), np.zeros((n // HOP + 1, KEYS), np.uint8)
    audio[70 * HOP] = 16384
    on[70, 5] = 1
    a, o, _ = crop([ClipView(audio, on, fr)], np.random.default_rng(0), 8, 40)
    assert a.shape == (8, 40 * HOP) and o.shape == (8, 40, KEYS)
    for i in range(8):
        if o[i].any():
            assert np.flatnonzero(a[i])[0] == np.flatnonzero(o[i].any(axis=1))[0] * HOP
