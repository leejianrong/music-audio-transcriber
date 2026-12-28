import numpy as np
import pytest

from mat.synth.band import ROLES, band_recipes
from mat.synth.mix import build_mix
from mat.synth.render import fluidsynth_available, soundfont_path

pytestmark = pytest.mark.integration


@pytest.mark.skipif(
    not (fluidsynth_available() and soundfont_path()), reason="needs fluidsynth and the soundfont"
)
@pytest.mark.parametrize("genre", ["pop", "classical"])
def test_band_stems_are_audible_and_sum_to_the_mix(genre: str) -> None:
    recipe = band_recipes((genre,), 1, seed=2)[0]
    clip = build_mix(recipe)
    expected = tuple(r for r in ROLES if r != "drums" or genre != "classical")
    assert tuple(clip.stems) == expected
    total = np.sum([a.astype(np.float64) for a in clip.stems.values()], axis=0)
    assert np.max(np.abs(total - clip.mix)) < 1e-5
    for role, audio in clip.stems.items():
        assert float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) > 1e-3, role
