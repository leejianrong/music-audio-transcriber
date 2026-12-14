import json
from pathlib import Path

import pytest
import soundfile as sf

from mat.cli import main
from mat.synth.mix import MixRecipe, build_mix, resolve

pytestmark = pytest.mark.integration


def test_mat_chain_runs_on_a_mix_file_and_reuses_the_cache(tmp_path: Path) -> None:
    mix = build_mix(resolve(MixRecipe(seed=3, bars=2, sample_rate=44100, bpm=120.0))).mix
    src = tmp_path / "in.wav"
    sf.write(str(src), mix, 44100)
    out = tmp_path / "job"
    assert main(["chain", str(src), "--out", str(out)]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert len(manifest["stages"]) == 5
    assert sorted(p.stem for p in (out / "notes").glob("*.json")) == [
        "bass", "drums", "other", "vocals"
    ]  # fmt: skip
    assert main(["chain", str(src), "--out", str(out)]) == 0
    assert all(s["cache_hit"] for s in json.loads((out / "manifest.json").read_text())["stages"])
