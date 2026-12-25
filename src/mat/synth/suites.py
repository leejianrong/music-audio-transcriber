"""Deterministic recipe suites: the same (name, n, seed) always yields the same recipes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import numpy as np

from mat.synth.recipe import AugmentSpec, Recipe
from mat.synth.render import SFZ_DIR
from mat.synth.theory import GENRES

# General MIDI programs used for fluidsynth: bass patches and melodic (voice-range) patches.
BASS_PROGRAMS = (32, 33, 34, 35)  # acoustic, finger, pick, fretless
MELODY_PROGRAMS = (52, 53, 54, 73, 71)  # choir aahs, voice oohs, synth voice, flute, clarinet
TONE_PATCHES = ("saw", "sine", "pluck")


def _pick(rng: np.random.Generator, options: tuple[float | None, ...]) -> float | None:
    return options[int(rng.integers(0, len(options)))]


def mono_recipes(
    renderer: Literal["tone", "fluidsynth"], n: int, seed: int = 0, augment: bool = True
) -> list[Recipe]:
    rng = np.random.default_rng(seed)
    out: list[Recipe] = []
    for i in range(n):
        instrument: Literal["voice", "bass"] = "bass" if i % 2 == 0 else "voice"
        kind: Literal["scale", "arpeggio", "melody"] = ("scale", "arpeggio", "melody")[i % 3]
        if renderer == "tone":
            patch = TONE_PATCHES[int(rng.integers(0, len(TONE_PATCHES)))]
        else:
            progs = BASS_PROGRAMS if instrument == "bass" else MELODY_PROGRAMS
            patch = f"gm:{progs[int(rng.integers(0, len(progs)))]}"
        aug = AugmentSpec()
        if augment:
            aug = AugmentSpec(
                gain_db=float(rng.uniform(-6, 0)),
                noise_snr_db=_pick(rng, (None, 40.0, 30.0, 25.0)) if i % 2 else None,
                highpass_hz=_pick(rng, (None, 30.0, 60.0)) if i % 3 == 0 else None,
                lowpass_hz=_pick(rng, (None, 4000.0, 8000.0)) if i % 3 == 1 else None,
                reverb_rt60_s=_pick(rng, (None, 0.3, 0.6, 1.0)) if i % 4 != 3 else None,
                reverb_wet=float(rng.uniform(0.1, 0.35)),
            )
        out.append(
            Recipe(
                seed=int(rng.integers(0, 2**31 - 1)),
                instrument=instrument,
                kind=kind,
                n_notes=int(rng.integers(12, 21)),
                bpm=float(rng.choice([80.0, 100.0, 120.0])),
                renderer=renderer,
                patch=patch,
                augment=aug,
            )
        )
    return out


PIANO_PROGRAMS = (0, 1, 2, 4)  # acoustic grand, bright acoustic, electric grand, electric piano 1


def sfz_piano() -> str:
    """The SFZ piano: $MAT_SFZ_PIANO, else the first .sfz under ~/.cache/mat/sfz/salamander."""
    env = os.environ.get("MAT_SFZ_PIANO")
    if env:
        return env
    found = sorted((SFZ_DIR / "salamander").rglob("*.sfz"))
    if not found:
        raise FileNotFoundError(
            "no SFZ piano: set MAT_SFZ_PIANO or put Salamander in " + str(SFZ_DIR)
        )
    return str(found[0])


def piano_recipes(
    renderer: Literal["tone", "fluidsynth", "sfizz"],
    n: int,
    seed: int = 0,
    augment: bool = True,
    human: float = 0.0,
    genres: tuple[str, ...] = (),
) -> list[Recipe]:
    rng = np.random.default_rng(seed)
    sfz = sfz_piano() if renderer == "sfizz" else None
    out: list[Recipe] = []
    for i in range(n):
        if renderer == "tone":
            patch = "pluck"
        elif renderer == "sfizz":
            patch = "sfz"
        else:
            patch = f"gm:{PIANO_PROGRAMS[int(rng.integers(0, len(PIANO_PROGRAMS)))]}"
        aug = AugmentSpec()
        if augment:
            aug = AugmentSpec(
                gain_db=float(rng.uniform(-6, 0)),
                noise_snr_db=_pick(rng, (None, 40.0, 30.0)) if i % 2 else None,
                reverb_rt60_s=_pick(rng, (None, 0.3, 0.6, 1.0)) if i % 4 != 3 else None,
                reverb_wet=float(rng.uniform(0.1, 0.35)),
            )
        seed_i = int(rng.integers(0, 2**31 - 1))
        kind: Literal["chords", "broken"] = "chords" if i % 2 == 0 else "broken"
        n_notes = int(rng.integers(8, 15))
        bpm = float(rng.choice([80.0, 100.0, 120.0]))
        genre = genres[i % len(genres)] if genres else ""
        if genre:
            bpm = float(rng.choice(GENRES[genre].bpm))
        out.append(
            Recipe(
                seed=seed_i,
                instrument="piano",
                kind=kind,
                n_notes=n_notes,
                genre=genre,  # type: ignore[arg-type]
                bpm=bpm,
                renderer=renderer,
                patch=patch,
                soundfont=sfz if renderer == "sfizz" else None,
                human=human,
                augment=aug,
            )
        )
    return out


def write_piano_corpus(
    out_dir: Path, n: int, seed: int = 0, renderer: Literal["tone", "fluidsynth"] = "tone"
) -> Path:
    """Render a seeded piano corpus (audio, ground truth, recipe per clip) plus a manifest.

    Symbolic sources are our own procedural generators only; no third-party scores or datasets.
    The manifest lists each clip's files and the BOM ids of everything that went into it.
    """
    import json

    from mat.synth.generate import build_clip, write_clip

    bom_ids = ["piano-procedural-generator"]
    bom_ids.append("tone-renderer" if renderer == "tone" else "musescore-general-sf3")
    clips = []
    for i, recipe in enumerate(piano_recipes(renderer, n, seed)):
        name = f"piano-{i:04d}"
        paths = write_clip(build_clip(recipe), out_dir, name)
        clips.append({"name": name, **{k: v.name for k, v in paths.items()}})
    manifest = out_dir / "manifest.json"
    manifest.write_text(
        json.dumps(
            {"suite": "piano", "seed": seed, "renderer": renderer, "bom": bom_ids, "clips": clips},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return manifest
