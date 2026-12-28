"""Harmony, bass-rhythm and melody statistics from multitrack MIDI (the Slakh layout)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pretty_midi

from mat.synth.theory import QUALITY

CHORD_QUALITIES = ("maj", "min", "dom7", "min7", "maj7", "dim")
WEIGHT = (1.0, 0.9, 0.8, 0.6)  # root, third, fifth, seventh
MAJOR, MINOR = (0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10)
BASS_PROGRAMS = range(32, 40)
FAMILIES = (
    "piano", "chromatic-percussion", "organ", "guitar", "bass", "strings", "ensemble", "brass",
    "reed", "pipe", "synth-lead", "synth-pad", "synth-effects", "ethnic", "percussive", "effects",
)  # fmt: skip


def family(inst: pretty_midi.Instrument) -> str:
    return "drums" if inst.is_drum else FAMILIES[inst.program // 8]


def _templates() -> list[tuple[int, str, np.ndarray]]:
    out = []
    for root in range(12):
        for q in CHORD_QUALITIES:
            w = np.full(12, -0.4)
            for iv, wt in zip(QUALITY[q], WEIGHT, strict=False):
                w[(root + iv) % 12] = wt
            out.append((root, q, w))
    return out


TEMPLATES = _templates()


def chord_of(profile: np.ndarray) -> tuple[int, str] | None:
    """The (root pitch class, quality) that best explains a bar's pitch-class weights."""
    if profile.sum() <= 0:
        return None
    p = profile / profile.sum()
    # a seventh chord must be earned: each tone past the triad costs a little
    score, root, q = max(
        (float(p @ w) - 0.06 * (len(QUALITY[qq]) - 3), r, qq) for r, qq, w in TEMPLATES
    )
    return (root, q) if score > 0 else None


def _bar_lines(pm: pretty_midi.PrettyMIDI) -> np.ndarray:
    """Bar start times plus the end of the last bar (get_downbeats stops at the last start)."""
    db = np.asarray(pm.get_downbeats())
    if len(db) >= 2 and pm.get_end_time() > db[-1] + 1e-6:
        db = np.append(db, db[-1] + (db[-1] - db[-2]))
    return db


def _is_four_four(pm: pretty_midi.PrettyMIDI) -> bool:
    return all(t.numerator == 4 and t.denominator == 4 for t in pm.time_signature_changes)


def _bar_profiles(pm: pretty_midi.PrettyMIDI, downbeats: np.ndarray) -> np.ndarray:
    prof = np.zeros((len(downbeats) - 1, 12))
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        w = 2.0 if inst.program in BASS_PROGRAMS else 1.0
        for n in inst.notes:
            lo = max(0, int(np.searchsorted(downbeats, n.start, side="right")) - 1)
            for b in range(lo, len(downbeats) - 1):
                if downbeats[b] >= n.end:
                    break
                overlap = min(n.end, downbeats[b + 1]) - max(n.start, downbeats[b])
                if overlap > 0:
                    prof[b, n.pitch % 12] += w * overlap
    return prof


def key_of(chords: list[tuple[int, str] | None]) -> tuple[int, str]:
    """(tonic, 'major'|'minor') whose scale holds the most chord roots.

    Loops such as I-V-vi-IV fit a major key and its relative minor equally, so the tonic chord
    also earns credit on the first and last bar, where songs usually rest.
    """
    tonic_q = {"major": "maj", "minor": "min"}
    best = (-1.0, 0, "major")
    for tonic in range(12):
        for mode, scale in (("major", MAJOR), ("minor", MINOR)):
            pcs = {(tonic + s) % 12 for s in scale}
            home = (tonic, tonic_q[mode])
            score = sum((c[0] in pcs) + 0.25 * (c == home) for c in chords if c)
            score += 0.75 * (chords[0] == home) + 0.5 * (chords[-1] == home)
            if score > best[0] + 1e-9:
                best = (score, tonic, mode)
    return best[1], best[2]


def _slots(notes: list[pretty_midi.Note], downbeats: np.ndarray) -> Counter[int]:
    """Bass onsets as a 16-slot mask per bar."""
    masks: dict[int, int] = {}
    for n in notes:
        b = int(np.searchsorted(downbeats, n.start, side="right")) - 1
        if 0 <= b < len(downbeats) - 1:
            frac = (n.start - downbeats[b]) / (downbeats[b + 1] - downbeats[b])
            masks[b] = masks.get(b, 0) | (1 << min(15, int(round(frac * 16))))
    return Counter(masks.values())


def _lead(pm: pretty_midi.PrettyMIDI) -> pretty_midi.Instrument | None:
    """The most melodic non-bass, non-drum track: mostly one note at a time, in a singing range."""
    best: tuple[float, pretty_midi.Instrument] | None = None
    for inst in pm.instruments:
        if inst.is_drum or inst.program in BASS_PROGRAMS or len(inst.notes) < 30:
            continue
        starts = np.array(sorted(n.start for n in inst.notes))
        mono = float(np.mean(np.diff(starts) > 0.02))
        mean_pitch = float(np.mean([n.pitch for n in inst.notes]))
        score = mono if 55 <= mean_pitch <= 90 else 0.0
        if score > 0.8 and (best is None or score > best[0]):
            best = (score, inst)
    return best[1] if best else None


def mine_midis(paths: Iterable[Path], top: int = 200) -> dict[str, Any]:
    """Chord progressions (relative to the key), bass rhythms, melodic intervals, lineups."""
    prog: Counter[tuple[tuple[int, str], ...]] = Counter()
    trans: Counter[tuple[tuple[int, str], tuple[int, str]]] = Counter()
    bass: Counter[int] = Counter()
    intervals: Counter[int] = Counter()
    durations: Counter[float] = Counter()
    lineups: Counter[str] = Counter()
    tempos: Counter[int] = Counter()
    modes: Counter[str] = Counter()
    used = skipped = 0
    for path in paths:
        try:
            pm = pretty_midi.PrettyMIDI(str(path))
            downbeats = _bar_lines(pm)
        except Exception:  # a corrupt file is skipped and counted, not fatal
            skipped += 1
            continue
        if not _is_four_four(pm) or len(downbeats) < 9:
            skipped += 1
            continue
        used += 1
        chords = [chord_of(p) for p in _bar_profiles(pm, downbeats)]
        tonic, mode = key_of(chords)
        modes[mode] += 1
        rel = [((c[0] - tonic) % 12, c[1]) if c else None for c in chords]
        for i in range(0, len(rel) - 3, 4):
            window = rel[i : i + 4]
            if all(window):
                prog[tuple(window)] += 1  # type: ignore[arg-type]
        for a, b in zip(rel, rel[1:], strict=False):
            if a and b:
                trans[(a, b)] += 1
        for inst in pm.instruments:
            if inst.program in BASS_PROGRAMS and not inst.is_drum:
                bass.update(_slots(inst.notes, downbeats))
        lead = _lead(pm)
        if lead:
            ns = sorted(lead.notes, key=lambda n: n.start)
            beat = float(np.median(np.diff(pm.get_beats()))) or 0.5
            intervals.update(
                int(np.clip(b.pitch - a.pitch, -12, 12)) for a, b in zip(ns, ns[1:], strict=False)
            )
            durations.update(round(round((n.end - n.start) / beat * 4) / 4, 2) for n in ns)
        lineups[",".join(sorted({family(i) for i in pm.instruments}))] += 1
        tempos[int(round(float(np.median(pm.get_tempo_changes()[1])) / 10)) * 10] += 1
    return {
        "source": "multitrack-midi",
        "files": {"used": used, "skipped": skipped},
        "modes": dict(modes),
        "progressions": [
            {"chords": [list(c) for c in p], "count": n} for p, n in prog.most_common(top)
        ],
        "transitions": [
            {"from": list(a), "to": list(b), "count": n} for (a, b), n in trans.most_common(top)
        ],
        "bass_rhythms": [{"mask": m, "count": n} for m, n in bass.most_common(top)],
        "melody_intervals": {str(k): v for k, v in sorted(intervals.items())},
        "melody_durations_beats": {str(k): v for k, v in sorted(durations.items()) if v > 2},
        "lineups": [{"families": k, "count": n} for k, n in lineups.most_common(30)],
        "tempos_bpm": {str(k): v for k, v in sorted(tempos.items())},
    }
