from pathlib import Path

import numpy as np
import pytest

from mat.pipeline.cache import StageCache, audio_from_bytes, audio_to_bytes, sha256_hex


class Counter:
    def __init__(self) -> None:
        self.calls: dict[str, int] = {}

    def stage(self, cache: StageCache, name: str, version: str, inputs: list[str], out: bytes):  # type: ignore[no-untyped-def]
        def compute() -> bytes:
            self.calls[name] = self.calls.get(name, 0) + 1
            return out

        return cache.run(name, f"{name}-model", version, inputs, compute)


def test_identical_inputs_return_the_cached_artifact(tmp_path: Path) -> None:
    c, cache = Counter(), StageCache(tmp_path)
    a = c.stage(cache, "separate", "1", ["mix"], b"stems")
    b = c.stage(cache, "separate", "1", ["mix"], b"stems")
    assert (a.hit, b.hit) == (False, True)
    assert a.data == b.data and a.sha256 == b.sha256 and c.calls["separate"] == 1


def test_changing_a_transcriber_version_recomputes_only_that_stage(tmp_path: Path) -> None:
    c, cache = Counter(), StageCache(tmp_path)

    def pipeline(transcribe_version: str) -> None:
        sep = c.stage(cache, "separate", "1", ["mix"], b"stems")
        c.stage(
            cache,
            "transcribe",
            transcribe_version,
            [sep.sha256],
            b"notes-" + transcribe_version.encode(),
        )

    pipeline("1")
    pipeline("2")
    assert c.calls == {"separate": 1, "transcribe": 2}


def test_a_changed_input_invalidates_downstream_stages(tmp_path: Path) -> None:
    c, cache = Counter(), StageCache(tmp_path)
    for stems in (b"stems-a", b"stems-b"):
        c.stage(cache, "transcribe", "1", [sha256_hex(stems)], b"notes")
    assert c.calls["transcribe"] == 2


def test_params_are_part_of_the_key(tmp_path: Path) -> None:
    cache = StageCache(tmp_path)
    assert cache.key("s", "m", "1", ["x"], {"a": 1}) != cache.key("s", "m", "1", ["x"], {"a": 2})
    assert cache.key("s", "m", "1", ["x"], {"a": 1, "b": 2}) == cache.key(
        "s", "m", "1", ["x"], {"b": 2, "a": 1}
    )


def test_a_failed_compute_leaves_nothing_behind(tmp_path: Path) -> None:
    cache = StageCache(tmp_path)

    def boom() -> bytes:
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        cache.run("s", "m", "1", ["x"], boom)
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]
    assert cache.run("s", "m", "1", ["x"], lambda: b"ok").hit is False


def test_audio_round_trips_bit_exactly() -> None:
    a = np.linspace(-1, 1, 1000, dtype=np.float32)
    assert np.array_equal(audio_from_bytes(audio_to_bytes(a)), a)
