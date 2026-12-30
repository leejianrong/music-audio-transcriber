"""Random training crops from shards (numpy only; the loop turns them into tensors)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from mat.train.shards import HOP


@dataclass(frozen=True)
class ClipView:
    audio: npt.NDArray[np.int16]
    onset: npt.NDArray[np.uint8]
    frame: npt.NDArray[np.uint8]


def load_split(root: Path, split: str) -> list[ClipView]:
    """Every clip of `split` under `root`, as views into the loaded shard arrays."""
    manifest = json.loads((root / f"{split}.json").read_text())
    clips: list[ClipView] = []
    for name in manifest["shards"]:
        z = np.load(root / name)
        a = f = 0
        for n in z["lengths"]:
            frames = int(n) // HOP + 1
            clips.append(
                ClipView(
                    z["audio"][a : a + n], z["onset"][f : f + frames], z["frame"][f : f + frames]
                )
            )
            a, f = a + int(n), f + frames
    return clips


def crop(
    clips: list[ClipView], rng: np.random.Generator, batch: int, frames: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
    """`batch` random crops: audio `(B, frames*HOP)` and onset, frame rolls `(B, frames, 88)`."""
    audio: list[npt.NDArray[np.float32]] = []
    onset: list[npt.NDArray[np.uint8]] = []
    frame: list[npt.NDArray[np.uint8]] = []
    for i in rng.integers(0, len(clips), size=batch):
        c = clips[int(i)]
        start = int(rng.integers(0, max(1, len(c.onset) - frames)))
        a = np.zeros(frames * HOP, np.float32)
        seg = c.audio[start * HOP : (start + frames) * HOP]
        a[: len(seg)] = seg / 32768.0
        audio.append(a)
        for roll, dst in ((c.onset, onset), (c.frame, frame)):
            r = np.zeros((frames, roll.shape[1]), np.uint8)
            part = roll[start : start + frames]
            r[: len(part)] = part
            dst.append(r)
    return np.stack(audio), np.stack(onset), np.stack(frame)
