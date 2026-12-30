"""Piano rolls to notes (numpy only). Shared by the validation score and the model's transcriber."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from mat.core.note_events import Note, NoteEvents, Producer, Source
from mat.train.shards import HOP, LOW, SR

Probs = npt.NDArray[np.floating]


def notes_from_rolls(
    onset: Probs, frame: Probs, onset_thr: float = 0.5, frame_thr: float = 0.5
) -> list[tuple[float, float, int]]:
    """`(onset_s, offset_s, pitch)` from `(frames, 88)` onset and frame probabilities.

    An onset is a local peak above `onset_thr`. The note runs while the frame roll stays above
    `frame_thr`, and stops at the next onset of the same key (a repeated note).
    """
    padded = np.pad(onset, ((1, 1), (0, 0)))
    peaks = (onset >= onset_thr) & (onset > padded[:-2]) & (onset >= padded[2:])
    out: list[tuple[float, float, int]] = []
    for k in range(onset.shape[1]):
        starts = np.flatnonzero(peaks[:, k])
        for i, a in enumerate(starts):
            limit = starts[i + 1] if i + 1 < len(starts) else len(frame)
            b = a + 1
            while b < limit and frame[b, k] >= frame_thr:
                b += 1
            out.append((a * HOP / SR, b * HOP / SR, LOW + k))
    return sorted(out)


def to_events(notes: list[tuple[float, float, int]], duration_s: float, sha256: str) -> NoteEvents:
    return NoteEvents(
        source=Source(sha256=sha256, duration_s=duration_s),
        instrument="piano",
        producer=Producer(model_id="piano-onsets-frames", model_version="0"),
        notes=[
            Note(id=f"n{i}", onset_s=a, offset_s=b, pitch=p, confidence=1.0)
            for i, (a, b, p) in enumerate(notes)
        ],
    )
