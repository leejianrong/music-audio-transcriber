import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mat.train.loop import fit, loss_fn  # noqa: E402
from mat.train.model import PianoNet  # noqa: E402
from mat.train.shards import HOP, KEYS, write_shards  # noqa: E402


def test_the_network_returns_onset_and_frame_logits_per_frame() -> None:
    on, fr = PianoNet().eval()(torch.zeros(2, 32 * HOP))
    assert on.shape == fr.shape == (2, 32, KEYS)


def test_the_loss_can_be_driven_down_on_one_batch() -> None:
    torch.manual_seed(0)
    model, rng = PianoNet(), np.random.default_rng(0)
    audio = torch.from_numpy(rng.standard_normal((2, 32 * HOP)).astype(np.float32) * 0.1)
    onset = torch.from_numpy((rng.random((2, 32, KEYS)) < 0.01).astype(np.float32))
    frame = torch.from_numpy((rng.random((2, 32, KEYS)) < 0.05).astype(np.float32))
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    first = last = 0.0
    for _ in range(60):
        loss = loss_fn(model, audio, onset, frame)
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(loss.detach())
        first = first or last
    assert last < 0.5 * first


def test_fit_resumes_from_its_checkpoint(tmp_path: Path) -> None:
    data, out = tmp_path / "data", tmp_path / "run"
    for split in ("train", "val"):
        write_shards(data, split, 2, renderer="tone")  # type: ignore[arg-type]
    kw = dict(batch=2, frames=32, eval_every=2, save_every=2, device="cpu")
    fit(data, out, steps=2, **kw)  # type: ignore[arg-type]
    assert (out / "last.pt").exists() and (out / "best.pt").exists()
    done = fit(data, out, steps=4, **kw)  # type: ignore[arg-type]
    assert done["step"] == 4
    steps = [json.loads(line)["step"] for line in (out / "log.jsonl").read_text().splitlines()]
    assert steps == [2, 4]  # the second call continued at step 2, not from scratch


def test_a_saved_checkpoint_loads_as_a_transcriber(tmp_path: Path) -> None:
    from mat.core.note_events import NoteEvents
    from mat.train.transcriber import load_transcriber

    torch.save({"model": PianoNet().state_dict()}, tmp_path / "best.pt")
    tr = load_transcriber(tmp_path / "best.pt")
    ev = tr(np.zeros(44100, np.float32), 44100)  # 1 s at another rate: resampled to 22.05 kHz
    assert isinstance(ev, NoteEvents) and abs(ev.source.duration_s - 1.0) < 0.01


def test_eval_with_a_model_scores_it_beside_the_baseline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from mat.cli import main

    torch.save({"model": PianoNet().state_dict()}, tmp_path / "best.pt")
    argv = ["eval", "--suite", "piano", "--n", "2", "--model", str(tmp_path / "best.pt"), "--json"]
    assert main(argv) == 0
    names = [r["transcriber"] for r in json.loads(capsys.readouterr().out)]
    assert names == ["cqt-poly-baseline", "piano-onsets-frames (best.pt)"]
