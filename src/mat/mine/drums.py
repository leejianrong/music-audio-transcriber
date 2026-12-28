"""Drum-bar statistics from the Groove MIDI Dataset layout (info.csv plus .mid files)."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pretty_midi

CLASSES: dict[str, frozenset[int]] = {
    "kick": frozenset({35, 36}),
    "snare": frozenset({37, 38, 39, 40}),
    "hat": frozenset({42, 44, 46}),
    "tom": frozenset({41, 43, 45, 47, 48, 50}),
    "cymbal": frozenset({49, 51, 52, 53, 55, 57, 59}),
}
SLOTS = 16  # sixteenth notes in a 4/4 bar


def bar_masks(pm: pretty_midi.PrettyMIDI) -> list[dict[str, int]]:
    """Per bar, one bitmask over 16 sixteenth slots for each drum class (bit i = slot i)."""
    beats = pm.get_beats()
    bars: dict[int, dict[str, int]] = {}
    for inst in pm.instruments:
        if not inst.is_drum:
            continue
        for n in inst.notes:
            cls = next((c for c, ps in CLASSES.items() if n.pitch in ps), None)
            if cls is None:
                continue
            i = max(0, int(np.searchsorted(beats, n.start, side="right")) - 1)
            span = (beats[i + 1] - beats[i]) if i + 1 < len(beats) else 0.5
            slot = int(round((i + (n.start - beats[i]) / span) * 4))
            bar = bars.setdefault(slot // SLOTS, {c: 0 for c in CLASSES})
            bar[cls] |= 1 << (slot % SLOTS)
    return [bars[k] for k in sorted(bars)]


def mine_drums(root: Path, top: int = 50) -> dict[str, Any]:
    """Count distinct drum bars per style family and kind (beat or fill) in a GMD-style folder."""
    counts: dict[str, Counter[tuple[int, ...]]] = {}
    skipped = 0
    with (root / "info.csv").open() as f:
        for row in csv.DictReader(f):
            if row["time_signature"] != "4-4":
                continue
            try:
                pm = pretty_midi.PrettyMIDI(str(root / row["midi_filename"]))
            except Exception:  # a corrupt file is skipped and counted, not fatal
                skipped += 1
                continue
            key = f"{row['style'].split('/')[0]}/{row['beat_type']}"
            c = counts.setdefault(key, Counter())
            for bar in bar_masks(pm):
                if sum(bin(m).count("1") for m in bar.values()) >= 4:
                    c[tuple(bar[k] for k in CLASSES)] += 1
    return {
        "source": "groove-midi",
        "classes": list(CLASSES),
        "skipped_files": skipped,
        "groups": {
            k: {
                "bars": sum(c.values()),
                "patterns": [{"masks": list(p), "count": n} for p, n in c.most_common(top)],
            }
            for k, c in sorted(counts.items())
        },
    }
