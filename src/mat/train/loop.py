"""Train the piano model: resumable, with a validation note-F1 and the stop rules.

Checkpoints are written atomically every `save_every` steps and `fit` resumes from `last.pt`, so a
Colab disconnect costs minutes. Training stops at `steps`, or after `patience` evaluations in a
row without a better validation F1.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from mat.eval.notes import note_scores
from mat.train.data import ClipView, crop, load_split
from mat.train.decode import notes_from_rolls, to_events
from mat.train.model import PianoNet
from mat.train.shards import HOP, SR

ONSET_POS_WEIGHT = 4.0  # onsets are about 1 in 4000 cells; plain BCE learns to say "never"
VAL_CLIPS = 24


def loss_fn(
    model: nn.Module, audio: torch.Tensor, onset: torch.Tensor, frame: torch.Tensor
) -> torch.Tensor:
    on_logit, fr_logit = model(audio)
    weight = torch.tensor(ONSET_POS_WEIGHT, device=audio.device)
    return F.binary_cross_entropy_with_logits(
        on_logit, onset, pos_weight=weight
    ) + F.binary_cross_entropy_with_logits(fr_logit, frame)


def _batch(
    clips: list[ClipView], rng: np.random.Generator, batch: int, frames: int, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a, o, f = crop(clips, rng, batch, frames)
    return (
        torch.from_numpy(a).to(device),
        torch.from_numpy(o).float().to(device),
        torch.from_numpy(f).float().to(device),
    )


@torch.no_grad()
def validate(model: nn.Module, clips: list[ClipView], device: str) -> dict[str, float]:
    """Mean onset F1 (50 ms) of decoded model notes against notes decoded from the true rolls."""
    model.eval()
    f1s: list[float] = []
    for c in clips:
        audio = torch.from_numpy(c.audio[: (len(c.onset) - 1) * HOP] / 32768.0).float()
        on, fr = model(audio.unsqueeze(0).to(device))
        est = notes_from_rolls(
            torch.sigmoid(on)[0].cpu().numpy(), torch.sigmoid(fr)[0].cpu().numpy()
        )
        ref = notes_from_rolls(c.onset.astype(float), c.frame.astype(float))
        dur = len(c.audio) / SR
        f1s.append(note_scores(to_events(ref, dur, "0" * 64), to_events(est, dur, "0" * 64)).f1)
    return {"val_f1": float(np.mean(f1s))}


def _save(path: Path, state: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # a disconnect mid-write must never leave a torn last.pt


def fit(
    data: Path,
    out: Path,
    steps: int = 20000,
    batch: int = 16,
    frames: int = 256,
    lr: float = 6e-4,
    eval_every: int = 500,
    save_every: int = 250,
    patience: int = 3,
    seed: int = 0,
    device: str | None = None,
) -> dict[str, float]:
    """Train on `data/train.json` shards, validate on `val.json`; returns the best validation."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out.mkdir(parents=True, exist_ok=True)
    train, val = load_split(data, "train"), load_split(data, "val")[:VAL_CLIPS]
    torch.manual_seed(seed)
    model = PianoNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    step, best, bad = 0, -1.0, 0
    last = out / "last.pt"
    if last.exists():
        s = torch.load(last, map_location=device)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        step, best, bad = s["step"], s["best"], s["bad"]
    rng = np.random.default_rng([seed, step])  # resumed runs draw fresh crops, not a replay
    log = out / "log.jsonl"
    t0 = time.time()
    while step < steps and bad < patience:
        model.train()
        loss = loss_fn(model, *_batch(train, rng, batch, frames, device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step % eval_every == 0 or step == steps:
            m = {
                "step": step,
                "loss": float(loss.detach()),
                "secs": round(time.time() - t0),
                **validate(model, val, device),
            }
            if m["val_f1"] > best:
                best, bad = m["val_f1"], 0
                _save(out / "best.pt", {"model": model.state_dict(), "step": step, "val_f1": best})
            else:
                bad += 1
            with log.open("a") as f:
                f.write(json.dumps(m) + "\n")
            print(json.dumps(m), flush=True)
        if step % save_every == 0 or step == steps or bad >= patience:
            _save(
                last,
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "step": step,
                    "best": best,
                    "bad": bad,
                },
            )
    return {"step": float(step), "best_val_f1": best}
