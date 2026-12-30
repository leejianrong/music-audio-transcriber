"""The trained piano model as a transcriber `(audio, sample_rate) -> NoteEvents`."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from scipy.signal import resample_poly

from mat.core.note_events import NoteEvents
from mat.train.decode import notes_from_rolls, to_events
from mat.train.model import PianoNet
from mat.train.shards import HOP, SR


def load_transcriber(
    ckpt: Path, device: str = "cpu"
) -> Callable[[npt.NDArray[np.float32], int], NoteEvents]:
    model = PianoNet().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    model.eval()

    def transcribe(y: npt.NDArray[np.float32], sr: int) -> NoteEvents:
        x = resample_poly(y, SR, sr).astype(np.float32) if sr != SR else y
        n = len(x) // HOP * HOP  # whole frames; the tail under one hop holds no onset
        with torch.no_grad():
            on, fr = model(torch.from_numpy(x[:n]).unsqueeze(0).to(device))
        notes = notes_from_rolls(
            torch.sigmoid(on)[0].cpu().numpy(), torch.sigmoid(fr)[0].cpu().numpy()
        )
        return to_events(notes, len(x) / SR, hashlib.sha256(y.tobytes()).hexdigest())

    return transcribe
