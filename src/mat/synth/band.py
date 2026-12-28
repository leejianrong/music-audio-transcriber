"""A band for a genre: drums, bass, guitar, keys and lead built from one chord plan (ADR-0004).

Every role follows the same `theory.plan` (key and one chord per bar), so the parts agree the way
a band does. Roles are positions, not instruments: in classical, `guitar` is a string section and
there are no drums, so the stems of a piece are whichever roles it has.
"""

from __future__ import annotations

import numpy as np

from mat.synth.mix import MixRecipe
from mat.synth.recipe import SymNote
from mat.synth.theory import GENRES, QUALITY, Plan, _melody, _swing, _voice, plan

ROLES = ("drums", "bass", "guitar", "keys", "lead")
KICK, SIDE_STICK, SNARE, HAT_PEDAL, HAT_CLOSED, HAT_OPEN = 36, 37, 38, 44, 42, 46
TOM_LOW, TOM_MID, TOM_HIGH, CRASH, RIDE = 45, 47, 50, 49, 51

# General MIDI programs a role may use, per genre.
PROGRAMS: dict[str, dict[str, tuple[int, ...]]] = {
    "pop": {"bass": (33, 34), "guitar": (25, 27), "keys": (0, 4), "lead": (73, 56, 80)},
    "blues": {"bass": (33, 35), "guitar": (27, 26), "keys": (16, 4), "lead": (22, 29, 65)},
    "jazz": {"bass": (32, 33), "guitar": (26,), "keys": (0, 4), "lead": (66, 65, 56)},
    "classical": {"bass": (43, 32), "guitar": (48, 49), "keys": (0,), "lead": (40, 73, 68)},
    "rock": {"bass": (34,), "guitar": (29, 30), "keys": (16, 18), "lead": (29, 30)},
    "metal": {"bass": (34,), "guitar": (30,), "keys": (16, 19), "lead": (30, 29)},
}
# (rhythm, voicing kind) a role may play, per genre.
GUITAR = {
    "pop": (("strum", "chord"), ("half", "chord")),
    "blues": (("half", "chord"), ("charleston", "chord")),
    "jazz": (("quarters", "shell"),),
    "classical": (("whole", "chord"),),
    "rock": (("eighths", "power"), ("half", "power")),
    "metal": (("eighths", "power"),),
}
KEYS = {
    "pop": (("whole", "chord"),),
    "blues": (("whole", "chord"), ("offbeat", "chord")),
    "jazz": (("charleston", "chord"),),
    "classical": (("arp", "chord"),),
    "rock": (("whole", "chord"),),
    "metal": (("whole", "power"),),
}
RHYTHM: dict[str, tuple[tuple[float, float], ...]] = {
    "whole": ((0, 4),),
    "half": ((0, 2), (2, 2)),
    "strum": ((0, 1.5), (1.5, 0.5), (2, 1.5), (3.5, 0.5)),
    "charleston": ((0, 1.5), (1.5, 0.5), (3, 0.5)),
    "quarters": tuple((float(i), 0.9) for i in range(4)),
    "offbeat": tuple((i + 0.5, 0.4) for i in range(4)),
    "eighths": tuple((i * 0.5, 0.45) for i in range(8)),
}
CHUGS = ((0, 1, 2, 3, 4, 5, 6, 7), (0, 1, 2, 4, 5, 6), (0, 1, 3, 4, 6, 7))


def _pick[T](rng: np.random.Generator, options: tuple[T, ...]) -> T:
    return options[int(rng.integers(0, len(options)))]


def _drums(genre: str, rng: np.random.Generator, nbars: int) -> list[SymNote]:
    sw = GENRES[genre].swing
    out: list[SymNote] = []
    for i in range(nbars):
        t0 = 4.0 * i

        def hit(t: float, pitch: int, t0: float = t0) -> None:
            out.append(SymNote(t0 + _swing(t, sw), 0.25, pitch))

        fill = i % 4 == 3 and rng.random() < 0.5
        end = 3.0 if fill else 4.0  # a fill replaces the last beat of time-keeping
        if genre == "jazz":
            for t in (0, 1, 1.667, 2, 3, 3.667):
                if t < end:
                    out.append(SymNote(t0 + t, 0.25, RIDE))
            for t in (1, 3):
                hit(t, HAT_PEDAL)
            if rng.random() < 0.3:
                hit(0, KICK)
            if rng.random() < 0.5:
                hit(float(rng.choice([1.5, 2.5, 3.5])), SNARE)
        else:
            kicks = [k * 0.5 for k in range(8)] if genre == "metal" else [0.0, 2.0]
            if genre in ("pop", "rock") and rng.random() < 0.4:
                kicks.append(2.5)
            for t in kicks:
                hit(t, KICK)
            for t in (1.0, 3.0):
                hit(t, SIDE_STICK if genre == "blues" else SNARE)
            keeper = RIDE if genre == "metal" else HAT_CLOSED
            for k in range(8):
                if k * 0.5 < end:
                    hit(
                        k * 0.5,
                        HAT_OPEN if (k == 7 and genre == "pop" and rng.random() < 0.4) else keeper,
                    )
            if genre in ("rock", "metal") and i % 4 == 0:
                hit(0, CRASH)
        if fill:
            for t, p in zip((3.0, 3.25, 3.5, 3.75), (SNARE, SNARE, TOM_HIGH, TOM_MID), strict=True):
                hit(t, p)
    return out


def _near(pc: int, prev: int, lo: int, hi: int) -> int:
    return min((p for p in range(lo, hi + 1) if p % 12 == pc), key=lambda p: abs(p - prev))


def _bass(genre: str, rng: np.random.Generator, pl: Plan) -> list[SymNote]:
    lo, hi = (36, 55) if genre == "classical" else (28, 52)
    out: list[SymNote] = []
    prev = lo + 6
    for i, bar in enumerate(pl.bars):
        t0 = 4.0 * i
        root = _near(bar.root_pc, prev, lo, lo + 11)
        notes: list[tuple[float, float, int]]
        if genre == "classical":
            notes = [(0, 2, root), (2, 2, root + 7)]
        elif genre == "blues":
            ivs = (0, 4, 7, 9) if i % 2 == 0 else (0, 10, 9, 7)
            notes = [(float(k), 0.9, root + iv) for k, iv in enumerate(ivs)]
        elif genre == "jazz":  # walking: root, two chord tones, then a chromatic approach
            nxt = pl.bars[(i + 1) % len(pl.bars)].root_pc
            tones = [(bar.root_pc + v) % 12 for v in QUALITY[bar.quality][1:]]
            walk = [root, *(_near(int(rng.choice(tones)), root, lo, hi) for _ in range(2))]
            target = _near(nxt, walk[-1], lo, hi)
            walk.append(target + (1 if target < walk[-1] else -1))
            notes = [(float(k), 0.9, p) for k, p in enumerate(walk)]
        elif genre == "metal":
            keep = _pick(rng, CHUGS)
            notes = [(k * 0.5, 0.45, root) for k in keep]
        elif genre == "rock":
            notes = [(k * 0.5, 0.45, root) for k in range(8)]
        else:  # pop
            notes = [
                (0, 1.5, root),
                (1.5, 0.5, root),
                (2, 1, root),
                (3, 0.5, root),
                (3.5, 0.5, root + 7),
            ]
        out += [SymNote(t0 + _swing(t, GENRES[genre].swing), d, p) for t, d, p in notes]
        prev = notes[-1][2]
    return out


def _chords(
    table: dict[str, tuple[tuple[str, str], ...]],
    genre: str,
    rng: np.random.Generator,
    pl: Plan,
    lo: int,
    hi: int,
) -> list[SymNote]:
    rhythm, kind = _pick(rng, table[genre])
    sw = pl.genre.swing
    out: list[SymNote] = []
    voicing: list[int] | None = None
    for i, bar in enumerate(pl.bars):
        ivs = QUALITY[bar.quality]
        if kind == "power":
            pcs = [bar.root_pc, (bar.root_pc + 7) % 12]
        elif kind == "shell":
            pcs = [(bar.root_pc + ivs[1]) % 12, (bar.root_pc + ivs[-1]) % 12]
        else:
            pcs = [(bar.root_pc + v) % 12 for v in ivs]
        voicing = _voice(pcs, voicing, lo, hi)
        if rhythm == "arp":
            seq = (voicing + voicing[-2:0:-1]) * 2
            out += [SymNote(4.0 * i + k * 0.5, 0.5, p) for k, p in enumerate(seq[:8])]
        else:
            out += [
                SymNote(4.0 * i + _swing(t, sw), d, p) for t, d in RHYTHM[rhythm] for p in voicing
            ]
    return out


def band_piece(genre: str, rng: np.random.Generator) -> dict[str, list[SymNote]]:
    """Symbolic parts by role; roles with no notes (drums in classical) are left out."""
    pl = plan(genre, rng)
    parts = {
        "drums": [] if genre == "classical" else _drums(genre, rng, len(pl.bars)),
        "bass": _bass(genre, rng, pl),
        "guitar": _chords(GUITAR, genre, rng, pl, 52, 64),
        "keys": _chords(KEYS, genre, rng, pl, 55, 67),
        "lead": _melody(rng, pl.genre, pl.bars, 62, 84),
    }
    return {r: n for r, n in parts.items() if n}


GAIN_DB = {"drums": -2.0, "bass": -1.0, "guitar": -4.0, "keys": -6.0, "lead": -1.0}
REVERB_S = {
    "drums": (None, 0.3),
    "bass": (None,),
    "guitar": (None, 0.5),
    "keys": (None, 0.6, 1.0),
    "lead": (None, 0.4, 0.8),
}


def band_recipes(genres: tuple[str, ...], n: int, seed: int = 0) -> list[MixRecipe]:
    rng = np.random.default_rng(seed)
    out: list[MixRecipe] = []
    for i in range(n):
        genre = genres[i % len(genres)]
        s = int(rng.integers(0, 2**31 - 1))
        bpm = _pick(rng, GENRES[genre].bpm)
        bars = len(plan(genre, np.random.default_rng(s)).bars)
        out.append(
            resolve_band(MixRecipe(seed=s, bpm=bpm, bars=bars, renderer="fluidsynth", genre=genre))
        )
    return out


def resolve_band(recipe: MixRecipe) -> MixRecipe:
    """Fill the per-role patch, gain and reverb from the seed (idempotent if already filled)."""
    if recipe.patches and recipe.gains_db:
        return recipe
    rng = np.random.default_rng(recipe.seed + 101)
    patches = {"drums": "kit"} | {
        r: f"gm:{_pick(rng, progs)}" for r, progs in PROGRAMS[recipe.genre].items()
    }
    gains = {r: g + float(rng.uniform(-3.0, 3.0)) for r, g in GAIN_DB.items()}
    reverbs = {r: _pick(rng, opts) for r, opts in REVERB_S.items()}
    return MixRecipe(
        seed=recipe.seed, bpm=recipe.bpm, bars=recipe.bars, renderer="fluidsynth",
        sample_rate=recipe.sample_rate, genre=recipe.genre, patches=patches, gains_db=gains,
        reverb_rt60_s=reverbs,
    )  # fmt: skip
