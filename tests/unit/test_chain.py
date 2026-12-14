import json
from pathlib import Path

import numpy as np

from mat.pipeline.cache import StageCache
from mat.pipeline.chain import run_chain
from mat.separate.baselines import IdentitySeparator
from mat.synth.mix import STEMS, MixRecipe, build_mix, resolve

SR = 22050


def _mix() -> np.ndarray:
    return build_mix(resolve(MixRecipe(seed=3, bars=2, sample_rate=SR, bpm=120.0))).mix


def test_chain_writes_inspectable_artifacts_and_one_notes_file_per_stem(tmp_path: Path) -> None:
    r = run_chain(_mix(), SR, tmp_path / "job", IdentitySeparator(), StageCache(tmp_path / "c"))
    job = tmp_path / "job"
    assert (job / "mix.wav").is_file() and r.manifest.is_file()
    for s in STEMS:
        assert (job / "stems" / f"{s}.wav").is_file()
        assert json.loads((job / "notes" / f"{s}.json").read_text())["schema_version"] == 1
    assert {n.instrument for n in r.notes.values()} == {"voice", "drums", "bass", "other"}
    assert any(w.code == "no_transcriber" for w in r.notes["drums"].warnings)
    m = json.loads(r.manifest.read_text())
    assert len(m["stages"]) == 1 + len(STEMS)
    assert all(len(st["output_sha256"]) == 64 for st in m["stages"])


def test_rerun_hits_the_cache_for_every_stage(tmp_path: Path) -> None:
    cache, mix = StageCache(tmp_path / "c"), _mix()
    first = run_chain(mix, SR, tmp_path / "a", IdentitySeparator(), cache)
    second = run_chain(mix, SR, tmp_path / "b", IdentitySeparator(), cache)
    assert not any(s.cache_hit for s in first.stages)
    assert all(s.cache_hit for s in second.stages)
    assert {s: n.model_dump() for s, n in first.notes.items()} == {
        s: n.model_dump() for s, n in second.notes.items()
    }


def test_a_new_separator_version_recomputes_separation_not_unchanged_stem_transcription(
    tmp_path: Path,
) -> None:
    cache, mix = StageCache(tmp_path / "c"), _mix()
    run_chain(mix, SR, tmp_path / "a", IdentitySeparator(), cache)
    again = run_chain(mix, SR, tmp_path / "b", IdentitySeparator(), cache, separator_version="2")
    hits = {s.stage: s.cache_hit for s in again.stages}
    assert hits["separate"] is False
    assert all(hits[f"transcribe:{s}"] for s in STEMS)  # identical stem bytes, same transcribers
