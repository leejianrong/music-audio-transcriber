"""Pack synthetic piano clips into training shards: int16 audio plus onset and frame piano rolls.

A shard is one .npz (audio, per-clip offsets, labels). Audio and shards are a cache: the recipes
in the manifest regenerate them. Train, val and test draw from disjoint recipe seeds, so a held-out
clip is never a near-duplicate of a training clip.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy.signal import resample_poly

from mat.core.note_events import NoteEvents
from mat.synth.generate import build_clip
from mat.synth.suites import piano_recipes

SR = 22050
HOP = 512
LOW, HIGH = 21, 108  # A0..C8, the 88 piano keys
KEYS = HIGH - LOW + 1
SPLITS = ("train", "val", "test")

Roll = npt.NDArray[np.uint8]


def piano_rolls(truth: NoteEvents, n_samples: int) -> tuple[Roll, Roll]:
    """Onset and frame targets, `(frames, 88)` of 0/1, at SR/HOP frames per second."""
    n = n_samples // HOP + 1
    onset = np.zeros((n, KEYS), np.uint8)
    frame = np.zeros((n, KEYS), np.uint8)
    for note in truth.notes:
        if not LOW <= note.pitch <= HIGH:
            continue
        k = note.pitch - LOW
        a = min(int(round(note.onset_s * SR / HOP)), n - 1)
        b = min(max(int(round(note.offset_s * SR / HOP)), a + 1), n)
        onset[a, k] = 1
        frame[a:b, k] = 1
    return onset, frame


def split_seed(seed: int, split: str) -> int:
    """The `piano_recipes` seed for a split; `mat eval --model` uses the test one."""
    return seed * len(SPLITS) + SPLITS.index(split)


def write_shards(
    out: Path,
    split: Literal["train", "val", "test"],
    n: int,
    seed: int = 0,
    per_shard: int = 256,
    renderer: Literal["tone", "fluidsynth", "sfizz"] = "sfizz",
    genres: tuple[str, ...] = (),
    human: float = 1.0,
) -> Path:
    """Render `n` clips for `split` and write shards plus `<split>.json`; returns that manifest."""
    recipes = piano_recipes(renderer, n, split_seed(seed, split), human=human, genres=genres)
    out.mkdir(parents=True, exist_ok=True)
    shards: list[str] = []
    for s in range(0, n, per_shard):
        audio, onset, frame, lens = [], [], [], []
        for recipe in recipes[s : s + per_shard]:
            clip = build_clip(recipe)
            y = resample_poly(clip.audio, SR, clip.recipe.sample_rate)
            on, fr = piano_rolls(clip.truth, len(y))
            audio.append(np.round(np.clip(y, -1, 1) * 32767).astype(np.int16))
            onset.append(on)
            frame.append(fr)
            lens.append(len(y))
        name = f"{split}-{s // per_shard:04d}.npz"
        np.savez_compressed(
            out / name,
            audio=np.concatenate(audio),
            lengths=np.array(lens),
            onset=np.concatenate(onset),
            frame=np.concatenate(frame),
        )
        shards.append(name)
    manifest = out / f"{split}.json"
    manifest.write_text(
        json.dumps(
            {
                "split": split,
                "sample_rate": SR,
                "hop": HOP,
                "keys": [LOW, HIGH],
                "renderer": renderer,
                "seeds": [r.seed for r in recipes],
                "shards": shards,
            },
            indent=2,
        )
        + "\n"
    )
    return manifest
