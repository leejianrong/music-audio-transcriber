from pathlib import Path

import pytest

from mat.synth.recipe import Recipe, SymNote
from mat.synth.render import render, sfizz_command
from mat.synth.suites import piano_recipes, sfz_piano


def test_sfizz_command_names_the_three_files_and_the_rate() -> None:
    cmd = sfizz_command(Path("p.sfz"), Path("in.mid"), Path("out.wav"), 44100)
    assert cmd[0] == "sfizz_render"
    assert cmd[cmd.index("--sfz") + 1] == "p.sfz" and cmd[cmd.index("--samplerate") + 1] == "44100"


def test_sfizz_recipe_without_an_sfz_fails_clearly() -> None:
    r = Recipe(seed=1, instrument="piano", renderer="sfizz")
    with pytest.raises(FileNotFoundError, match="sfz instrument missing"):
        render(r, [SymNote(0.0, 1.0, 60)])


def test_piano_recipes_carry_the_sfz_path_for_sfizz(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    sfz = tmp_path / "p.sfz"
    sfz.write_text("")
    monkeypatch.setenv("MAT_SFZ_PIANO", str(sfz))
    assert sfz_piano() == str(sfz)
    recipes = piano_recipes("sfizz", 3, seed=0)
    assert {r.soundfont for r in recipes} == {str(sfz)} and {r.renderer for r in recipes} == {
        "sfizz"
    }
    assert piano_recipes("tone", 2, seed=0)[0].soundfont is None


def test_sfizz_is_refused_outside_the_piano_suite() -> None:
    from mat.cli import main

    assert main(["eval", "--suite", "mono", "--renderer", "sfizz"]) == 2
