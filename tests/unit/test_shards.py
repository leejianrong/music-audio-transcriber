from pathlib import Path

import numpy as np

from mat.core.note_events import Note, NoteEvents, Producer, Source
from mat.train.shards import HOP, KEYS, LOW, SPLITS, SR, piano_rolls, write_shards


def truth(*notes: tuple[float, float, int]) -> NoteEvents:
    return NoteEvents(
        source=Source(sha256="0" * 64, duration_s=2.0),
        instrument="piano",
        producer=Producer(model_id="t", model_version="1"),
        notes=[
            Note(id=f"n{i}", onset_s=a, offset_s=b, pitch=p, confidence=1.0)
            for i, (a, b, p) in enumerate(notes)
        ],
    )


def test_rolls_put_the_onset_on_one_frame_and_the_frame_roll_on_its_span() -> None:
    onset, frame = piano_rolls(truth((0.5, 1.0, 60)), SR * 2)
    k = 60 - LOW
    assert onset.shape == frame.shape == (SR * 2 // HOP + 1, KEYS)
    assert onset[:, k].sum() == 1 and onset[:, :k].sum() == onset[:, k + 1 :].sum() == 0
    hot = np.flatnonzero(frame[:, k])
    assert hot[0] == np.flatnonzero(onset[:, k])[0]
    assert abs((hot[-1] + 1 - hot[0]) * HOP / SR - 0.5) < 2 * HOP / SR


def test_notes_outside_the_88_keys_are_dropped() -> None:
    onset, _ = piano_rolls(truth((0.1, 0.5, 10), (0.1, 0.5, 120)), SR)
    assert onset.sum() == 0


def test_shards_hold_audio_and_labels_for_every_clip(tmp_path: Path) -> None:
    import json

    m = json.loads(write_shards(tmp_path, "val", 3, per_shard=2, renderer="tone").read_text())
    assert m["shards"] == ["val-0000.npz", "val-0001.npz"]
    total = 0
    for name in m["shards"]:
        z = np.load(tmp_path / name)
        assert z["audio"].dtype == np.int16 and z["audio"].shape[0] == z["lengths"].sum()
        frames = int(sum(n // HOP + 1 for n in z["lengths"]))
        assert z["onset"].shape == z["frame"].shape == (frames, KEYS) and z["onset"].any()
        total += len(z["lengths"])
    assert total == 3


def test_splits_never_share_a_recipe_seed(tmp_path: Path) -> None:
    import json

    seeds = [
        set(json.loads(write_shards(tmp_path, s, 6, renderer="tone").read_text())["seeds"])
        for s in SPLITS
    ]
    assert not (seeds[0] & seeds[1] or seeds[0] & seeds[2] or seeds[1] & seeds[2])


def test_the_eval_seed_for_the_test_split_reproduces_the_test_shard_recipes(tmp_path: Path) -> None:
    import json

    from mat.synth.suites import piano_recipes
    from mat.train.shards import split_seed

    seeds = json.loads(write_shards(tmp_path, "test", 4, renderer="tone").read_text())["seeds"]
    assert [r.seed for r in piano_recipes("tone", 4, split_seed(0, "test"))] == seeds
