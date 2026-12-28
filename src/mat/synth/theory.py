"""Genre theory as data, and a seeded piano piece built from it (ADR-0004).

A piece is one chord form (a list of one-bar chords in Roman-numeral offsets from the tonic), a
left-hand accompaniment pattern with voice leading, and a right-hand melody that follows the
chord-scale of each bar: chord tones on strong beats, motifs that repeat, scalar runs, phrase rests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mat.synth.recipe import PIANO_SPLIT, SymNote

# Interval sets (semitones above the root).
QUALITY: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "pow": (0, 7),
    "dom7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10), "m7b5": (0, 3, 6, 10),
}  # fmt: skip
# Scales and modes, as semitones from the tonic (the chord root, for chord-scales).
MODES: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10), "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11), "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10), "blues": (0, 3, 5, 6, 7, 10),
    "minor_pent": (0, 3, 5, 7, 10), "major_pent": (0, 2, 4, 7, 9),
}  # fmt: skip
CHORD_SCALE = {
    "maj": "major", "min": "minor", "dim": "locrian", "pow": "minor",
    "dom7": "mixolydian", "maj7": "lydian", "min7": "dorian", "m7b5": "locrian",
}  # fmt: skip

Chord = tuple[int, str]  # (root offset from the tonic in semitones, quality)

LH_LOW, LH_HIGH = 43, 55  # voicings live here; the bass root sits in 36..47
MELODY_LOW, MELODY_HIGH = PIANO_SPLIT + 2, 81


@dataclass(frozen=True)
class Form:
    chords: tuple[Chord, ...]  # one bar each
    scale: str | None = None  # melody scale over the whole form (overrides the chord-scale)


@dataclass(frozen=True)
class Genre:
    forms: tuple[Form, ...]
    bpm: tuple[float, ...]
    comps: tuple[str, ...]
    durs: tuple[float, ...]  # melody note lengths in beats
    swing: float = 0.0  # 1 = triplet feel: off-beat eighths move from 0.5 to 2/3
    rest_p: float = 0.08
    run_p: float = 0.1  # chance a bar ends in a four-note scalar run


def _x(chords: tuple[Chord, ...], n: int = 2) -> tuple[Chord, ...]:
    return chords * n


TONIC, II, III, IV, V, VI = 0, 2, 4, 5, 7, 9
BLUES: tuple[Chord, ...] = ((0, "dom7"),) * 4 + ((5, "dom7"),) * 2 + ((0, "dom7"),) * 2
BLUES += ((7, "dom7"), (5, "dom7"), (0, "dom7"), (7, "dom7"))

GENRES: dict[str, Genre] = {
    "pop": Genre(
        forms=(
            Form(_x(((TONIC, "maj"), (V, "maj"), (VI, "min"), (IV, "maj")))),
            Form(_x(((TONIC, "maj"), (IV, "maj"), (V, "maj"), (TONIC, "maj")))),
            Form(_x(((VI, "min"), (IV, "maj"), (TONIC, "maj"), (V, "maj")))),
            Form(_x(((TONIC, "maj"), (III, "min"), (IV, "maj"), (V, "maj")))),
            Form(_x(((TONIC, "maj"), (VI, "min"), (II, "min"), (V, "maj")))),
        ),
        bpm=(90.0, 100.0, 110.0, 124.0),
        comps=("backbeat", "arpeggio", "block"),
        durs=(0.5, 1.0, 1.0, 1.5, 2.0),
    ),
    "blues": Genre(
        forms=(
            Form(BLUES, "blues"),
            Form(BLUES[:1] + ((5, "dom7"),) + BLUES[2:], "blues"),
            Form(BLUES, "mixolydian"),
        ),
        bpm=(80.0, 100.0, 120.0),
        comps=("boogie",),
        durs=(0.5, 0.5, 1.0, 1.5),
        swing=1.0,
        run_p=0.15,
    ),
    "jazz": Genre(
        forms=(
            Form(_x(((II, "min7"), (V, "dom7"), (TONIC, "maj7"), (TONIC, "maj7")))),
            Form(_x(((TONIC, "maj7"), (VI, "min7"), (II, "min7"), (V, "dom7")))),
            Form(((III, "min7"), (VI, "dom7"), (II, "min7"), (V, "dom7")) + ((TONIC, "maj7"),) * 4),
            Form(_x(((II, "m7b5"), (V, "dom7"), (TONIC, "min7"), (TONIC, "min7")))),
        ),
        bpm=(100.0, 120.0, 140.0, 160.0),
        comps=("shell",),
        durs=(0.5, 0.5, 1.0, 1.0, 1.5, 2.0),
        swing=1.0,
        run_p=0.25,
    ),
    "classical": Genre(
        forms=(
            Form(_x(((TONIC, "maj"), (IV, "maj"), (V, "dom7"), (TONIC, "maj")))),
            Form(_x(((TONIC, "maj"), (VI, "min"), (II, "min"), (V, "dom7")))),
            Form(
                ((TONIC, "maj"), (V, "maj"), (VI, "min"), (III, "min"), (IV, "maj"), (TONIC, "maj"))
                + ((IV, "maj"), (V, "dom7"))
            ),
            Form(_x(((TONIC, "min"), (IV, "min"), (V, "dom7"), (TONIC, "min")))),
            Form(_x(((TONIC, "min"), (8, "maj"), (3, "maj"), (10, "maj")))),
        ),
        bpm=(72.0, 90.0, 110.0),
        comps=("alberti", "arpeggio", "block"),
        durs=(0.5, 0.5, 1.0, 1.0, 2.0),
        run_p=0.2,
    ),
    "rock": Genre(
        forms=(
            Form(_x(((TONIC, "maj"), (10, "maj"), (IV, "maj"), (TONIC, "maj"))), "minor_pent"),
            Form(_x(((TONIC, "maj"), (IV, "maj"), (V, "maj"), (IV, "maj")))),
            Form(_x(((TONIC, "maj"), (3, "maj"), (IV, "maj"), (TONIC, "maj"))), "minor_pent"),
            Form(_x(((TONIC, "maj"), (V, "maj"), (10, "maj"), (IV, "maj"))), "major_pent"),
        ),
        bpm=(100.0, 120.0, 140.0),
        comps=("backbeat", "power8"),
        durs=(0.5, 0.5, 1.0, 1.5),
        run_p=0.12,
    ),
    "metal": Genre(
        forms=(
            Form(_x(((TONIC, "pow"), (8, "pow"), (10, "pow"), (TONIC, "pow"))), "minor"),
            Form(_x(((TONIC, "pow"), (1, "pow"), (TONIC, "pow"), (3, "pow"))), "phrygian"),
            Form(_x(((TONIC, "pow"), (10, "pow"), (8, "pow"), (V, "pow"))), "minor"),
            Form(_x(((TONIC, "pow"), (TONIC, "pow"), (3, "pow"), (IV, "pow"))), "minor_pent"),
        ),
        bpm=(120.0, 140.0, 160.0, 180.0),
        comps=("power8",),
        durs=(0.5, 0.5, 1.0, 0.25),
        run_p=0.2,
    ),
}


def _pool(pcs: set[int], lo: int, hi: int) -> list[int]:
    return [p for p in range(lo, hi + 1) if p % 12 in pcs]


def _voice(
    upper_pcs: list[int], prev: list[int] | None, lo: int = LH_LOW, hi: int = LH_HIGH
) -> list[int]:
    """Place `upper_pcs` ascending inside the left hand, nearest (by mean pitch) to `prev`."""
    best: tuple[float, list[int]] | None = None
    for r in range(len(upper_pcs)):
        ps: list[int] = []
        for pc in upper_pcs[r:] + upper_pcs[:r]:
            p = (ps[-1] if ps else lo - 1) + 1
            ps.append(p + (pc - p) % 12)
        while ps[-1] > hi:
            ps = [p - 12 for p in ps]
        cost = abs(sum(ps) / len(ps) - (sum(prev) / len(prev) if prev else 49.0))
        if best is None or cost < best[0]:
            best = (cost, ps)
    assert best is not None
    return best[1]


def _comp(
    pattern: str, t0: float, root: int, voicing: list[int], quality: str, sw: float
) -> list[SymNote]:
    def n(t: float, d: float, p: int) -> SymNote:
        return SymNote(t0 + _swing(t, sw), d, p)

    tones = [root, *voicing]
    if pattern == "block":
        return [n(0, 4, p) for p in tones]
    if pattern == "alberti":
        seq = [root, voicing[-1], voicing[0], voicing[-1]] * 2
        return [n(i * 0.5, 0.5, p) for i, p in enumerate(seq)]
    if pattern == "arpeggio":
        seq = (tones + tones[-2:0:-1]) * 2
        return [n(i * 0.5, 0.5, p) for i, p in enumerate(seq[:8])]
    if pattern == "backbeat":
        return [n(0, 2, root), n(2, 2, root)] + [n(t, 1, p) for t in (1, 3) for p in voicing]
    if pattern == "boogie":
        return [n(i * 0.5, 0.5, root + iv) for i, iv in enumerate((0, 4, 7, 9, 10, 9, 7, 4))]
    if pattern == "shell":
        return [n(0, 1.5, root)] + [n(t, 0.5, p) for t in (1.5, 3.5) for p in voicing]
    # power8: eighth-note root + fifth
    return [n(i * 0.5, 0.5, p) for i in range(8) for p in (root, root + 7)]


def _swing(t: float, sw: float) -> float:
    return t + sw / 6 if t % 1 == 0.5 else t


@dataclass(frozen=True)
class _Bar:
    root_pc: int
    chord_pcs: set[int]
    scale_pcs: set[int]
    quality: str = ""


def _motif(
    rng: np.random.Generator, durs: tuple[float, ...], rest_p: float
) -> list[tuple[float, float, int]]:
    """One bar of (onset, dur, scale-step delta from the previous note); the first delta is 0."""
    out: list[tuple[float, float, int]] = []
    t, step = 0.0, 0
    while t < 4.0:
        d = min(float(rng.choice(durs)), 4.0 - t)
        if t == 0 or rng.random() >= rest_p:
            out.append((t, d, step))
            step = int(rng.choice([-2, -1, -1, 1, 1, 2, 0]))
        t += d
    return out


def _melody(
    rng: np.random.Generator,
    g: Genre,
    bars: list[_Bar],
    lo: int = MELODY_LOW,
    hi: int = MELODY_HIGH,
) -> list[SymNote]:
    notes: list[SymNote] = []
    prev = 69
    motif = _motif(rng, g.durs, g.rest_p)
    for i, bar in enumerate(bars):
        t0 = 4.0 * i
        pool = _pool(bar.scale_pcs, lo, hi)
        tones = _pool(bar.chord_pcs, lo, hi)
        if i % 4 == 0 or rng.random() < 0.4:
            motif = _motif(rng, g.durs, g.rest_p)  # else: repeat the last motif on the new chord
        if i == len(bars) - 1:  # land on the tonic chord root and hold
            root = min(
                tones, key=lambda p: (abs(p - prev), p) if p % 12 == bar.root_pc else (99, p)
            )
            notes.append(SymNote(t0, 4.0, root))
            break
        idx = pool.index(min(pool, key=lambda p: abs(p - prev) if p in tones else 99))
        bar_notes: list[SymNote] = []
        for j, (t, d, step) in enumerate(motif):
            if t >= 3.0 and i % 4 == 3:
                continue  # breathe at the end of each phrase
            idx = int(np.clip(idx + step, 0, len(pool) - 1))
            p = pool[idx]
            if j and t % 2 == 0:  # a strong beat: use a chord tone
                p = min(tones, key=lambda q: abs(q - p))
                idx = pool.index(p) if p in pool else idx
            bar_notes.append(SymNote(t0 + _swing(t, g.swing), d, p))
        if rng.random() < g.run_p and i % 4 != 3:
            sign = 1 if rng.random() < 0.5 else -1
            bar_notes = [n for n in bar_notes if n.onset_beat < t0 + 3.0]
            for k in range(4):
                idx = int(np.clip(idx + sign, 0, len(pool) - 1))
                bar_notes.append(SymNote(t0 + 3.0 + k * 0.25, 0.25, pool[idx]))
        if bar_notes:
            prev = bar_notes[-1].pitch
        notes += bar_notes
    return notes


@dataclass(frozen=True)
class Plan:
    genre: Genre
    tonic: int
    bars: list[_Bar]  # one per bar, with the chord and the melody scale of that bar


def plan(genre: str, rng: np.random.Generator) -> Plan:
    """Pick a chord form and a key; every part of a piece is built from this."""
    g = GENRES[genre]
    form = g.forms[int(rng.integers(0, len(g.forms)))]
    tonic = int(rng.integers(0, 12))
    bars: list[_Bar] = []
    for off, q in form.chords:
        root_pc = (tonic + off) % 12
        scale = MODES[form.scale] if form.scale else MODES[CHORD_SCALE[q]]
        base = tonic if form.scale else root_pc
        bars.append(
            _Bar(
                root_pc,
                {(root_pc + v) % 12 for v in QUALITY[q]},
                {(base + s) % 12 for s in scale},
                q,
            )
        )
    return Plan(g, tonic, bars)


def piano_piece(genre: str, rng: np.random.Generator) -> list[SymNote]:
    pl = plan(genre, rng)
    comp = pl.genre.comps[int(rng.integers(0, len(pl.genre.comps)))]
    left: list[SymNote] = []
    voicing: list[int] | None = None
    for i, bar in enumerate(pl.bars):
        root = 36 + (bar.root_pc - 36) % 12
        voicing = _voice([(bar.root_pc + v) % 12 for v in QUALITY[bar.quality][1:]], voicing)
        left += _comp(comp, 4.0 * i, root, voicing, bar.quality, pl.genre.swing)
    return sorted(_melody(rng, pl.genre, pl.bars) + left, key=lambda n: (n.onset_beat, n.pitch))
