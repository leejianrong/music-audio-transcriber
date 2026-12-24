import pytest

from mat.eval.piano import run_piano
from mat.synth.render import sfizz_available
from mat.synth.suites import sfz_piano

pytestmark = pytest.mark.integration


def _have_sfz() -> bool:
    try:
        sfz_piano()
    except FileNotFoundError:
        return False
    return True


@pytest.mark.skipif(
    not (sfizz_available() and _have_sfz()), reason="needs sfizz_render and an SFZ piano"
)
def test_piano_suite_runs_with_sfizz() -> None:
    s = run_piano("sfizz", n=2, seed=0).summary()
    assert s["clips"] == 2 and 0.0 <= float(s["f1"]) <= 1.0  # type: ignore[arg-type]
